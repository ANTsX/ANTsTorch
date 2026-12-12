import ants
from .backend_ops import run_registration
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from .._torch_compat import grid_sample


def _mat4(a_mat: np.ndarray, b_vec: np.ndarray) -> np.ndarray:
    m = np.eye(4, dtype=np.float64)
    m[:3, :3] = a_mat
    m[:3, 3] = b_vec
    return m


def _sample_scaleshear_params(fixed_com: np.ndarray, nsim: int, sd_affine: float = 0.075):
    """Draw ``nsim`` ANTsPy-equivalent ``scaleShear`` linear transforms around ``fixed_com``."""
    out = []
    ident = np.array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    for _ in range(int(nsim)):
        eps = np.random.normal(loc=0.0, scale=sd_affine, size=12)
        m_mat = (ident + eps[:9]).reshape(3, 3)
        a_sim = np.asarray(ants.polar_decomposition(m_mat)["P"], dtype=np.float64)
        t_sim = eps[9:]
        b_sim = fixed_com + t_sim - a_sim @ fixed_com
        out.append((a_sim, b_sim))
    return out


def _build_composed_affine_thetas(
    fixed_img: ants.ANTsImage,
    moving_img: ants.ANTsImage,
    sim_ab_list,
    a_fwd: np.ndarray,
    t_fwd: np.ndarray,
    c_fwd: np.ndarray,
) -> torch.Tensor:
    """Build ``(N, 3, 4)`` ``affine_grid(align_corners=True)`` matrices for ``compose([sim, fwd])``."""
    p_swap = np.array(
        [[0.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    shp_fix = np.asarray(fixed_img.shape, dtype=np.float64)
    fix_half = np.maximum(shp_fix - 1.0, 1.0) * 0.5
    n_fix = _mat4(np.diag(fix_half), fix_half)
    l_fix = _mat4(
        np.asarray(fixed_img.direction, dtype=np.float64) @ np.diag(np.asarray(fixed_img.spacing, dtype=np.float64)),
        np.asarray(fixed_img.origin, dtype=np.float64),
    )

    shp_mov = np.asarray(moving_img.shape, dtype=np.float64)
    m_mov = np.asarray(moving_img.direction, dtype=np.float64) @ np.diag(np.asarray(moving_img.spacing, dtype=np.float64))
    inv_m_mov = np.linalg.inv(m_mov)
    i_mov = _mat4(inv_m_mov, -inv_m_mov @ np.asarray(moving_img.origin, dtype=np.float64))
    n_mov = _mat4(np.diag(2.0 / np.maximum(shp_mov - 1.0, 1.0)), -np.ones(3, dtype=np.float64))

    t_fwd_4 = _mat4(a_fwd, c_fwd + t_fwd - a_fwd @ c_fwd)
    left = p_swap @ n_mov @ i_mov @ t_fwd_4
    right = l_fix @ n_fix @ p_swap

    thetas = np.empty((len(sim_ab_list), 3, 4), dtype=np.float32)
    for i, (a_sim, b_sim) in enumerate(sim_ab_list):
        t_sim_4 = _mat4(a_sim, b_sim)
        thetas[i] = (left @ t_sim_4 @ right)[:3, :].astype(np.float32)
    return torch.from_numpy(thetas)


def _warp_ants_affine_batch(
    moving_img: ants.ANTsImage,
    fixed_shape: tuple[int, ...],
    thetas: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """Warp ``moving_img`` onto ``fixed_shape`` across all rows of ``thetas`` on ``device``."""
    mov_np = np.ascontiguousarray(moving_img.numpy(), dtype=np.float32)
    mov_t = torch.from_numpy(mov_np).to(device=device, dtype=torch.float32)[None, None]
    n_batch = int(thetas.shape[0])
    mov_rep = mov_t.expand(n_batch, 1, -1, -1, -1)
    grid = F.affine_grid(thetas.to(device=device, dtype=torch.float32), size=(n_batch, 1, *fixed_shape), align_corners=True)
    return grid_sample(mov_rep, grid, mode="bilinear", padding_mode="zeros", align_corners=True)


def t1_grader(image, device=None, verbose=False, backend=None):
    """
    Supervised grader / scoring of T1-weighted brain MRI.

    Arguments
    ---------
    image : ANTsImage
        raw 3-D T1 brain image.

    verbose : boolean
        Print progress to the screen.

    backend : str, dict or None
        "ants" or "antstorch" for the template registration (key "registration").
        None uses antstorch.set_default_backend(), then ANTSTORCH_BACKEND, then "antstorch".

    Returns
    -------
    Data frame with letter grade and numeric score predictions.

    Example
    -------
    >>> image = ants.image_read(antspynet.get_antsxnet_data("mprage_hippmapp3r"))
    >>> grade_df = t1_grader(image)
    """

    from ..utilities import get_pretrained_network
    from ..utilities import get_antstorch_data
    from ..architectures import create_resnet_model_3d
    from ..utilities.device_manager import get_default_device, inference_context
    from ._cache import get_cached_data, get_cached_model

    if device is None:
        device = get_default_device()
    elif isinstance(device, str):
        device = torch.device(device)

    if image.dimension != 3:
        raise ValueError("Input image needs to be 3D.")

    ################################
    #
    # Prétraitement et Recalage
    #
    ################################

    t1 = ants.iMath(image - image.min(), "Normalize")
    bxt = ants.threshold_image(t1, 0.01, 1.0)
    t1 = ants.rank_intensity(t1, mask=bxt, get_mask=True)

    def _build_templates():
        templateb_file = get_antstorch_data("S_template3_brain")
        tpl_b = ants.image_read(templateb_file)
        tpl_b = ants.crop_image(tpl_b).resample_image((1, 1, 1))
        tpl_b = ants.pad_image_by_factor(tpl_b, 8)
        tpl_b_small = ants.resample_image(tpl_b, (2, 2, 2))
        fixed_com = np.asarray(ants.get_center_of_mass(tpl_b), dtype=np.float64)
        return tpl_b, tpl_b_small, fixed_com

    templateb, templatebsmall, fixed_com = get_cached_data(("t1_grader_templates_v1",), _build_templates)

    reg = run_registration(templatebsmall, t1, 'Affine',
                           backend=backend, device=device, verbose=verbose)

    nsim = 16
    sim_ab_list = _sample_scaleshear_params(fixed_com, nsim=nsim, sd_affine=0.075)
    fwdaffgd = ants.read_transform(reg['fwdtransforms'][0])
    fwd_params = np.asarray(fwdaffgd.parameters, dtype=np.float64)
    a_fwd = fwd_params[:9].reshape(3, 3)
    t_fwd = fwd_params[9:12]
    c_fwd = np.asarray(fwdaffgd.fixed_parameters, dtype=np.float64)
    thetas = _build_composed_affine_thetas(templateb, t1, sim_ab_list, a_fwd, t_fwd, c_fwd)

    score_nums = np.zeros(4)
    score_nums[3] = 0
    score_nums[2] = 1
    score_nums[1] = 2
    score_nums[0] = 3
    score_nums = score_nums.reshape((4, 1))

    ################################
    #
    # Chargement du modèle et des poids
    #
    ################################

    def _build_grader_model():
        weights_file_name = get_pretrained_network("resnet_grader_pytorch")
        mdl = create_resnet_model_3d(input_channel_size=1,
                                     lowest_resolution=32,
                                     number_of_outputs=4,
                                     cardinality=1,
                                     squeeze_and_excite=False)
        mdl.load_state_dict(torch.load(weights_file_name, map_location="cpu"))
        mdl.eval()
        return mdl.to(device=device, dtype=torch.float32)

    model = get_cached_model(("resnet_grader_pytorch", str(device)), _build_grader_model)

    def get_grade(score, probs):
        grade = 'f'
        if score >= 2.25:
            grade = 'a'
        elif score >= 1.5:
            grade = 'b'
        elif score >= 0.75:
            grade = 'c'

        probgradeindex = np.argmax(probs)
        probgrade = ['a', 'b', 'c', 'f'][probgradeindex]
        return [grade, probgrade, float(score)]

    gradelist_num = []
    gradelist_prob = []
    grade_score = []

    mov_t = torch.from_numpy(np.ascontiguousarray(t1.numpy(), dtype=np.float32)).to(device=device, dtype=torch.float32)[None, None]
    tpl_shape = tuple(int(d) for d in templateb.shape)
    chunk_sz = 2
    preds_all = []
    with torch.no_grad():
        for s in range(0, nsim, chunk_sz):
            e = min(nsim, s + chunk_sz)
            bc = e - s
            th_b = thetas[s:e].to(device=device, dtype=torch.float32)
            grid = F.affine_grid(th_b, size=(bc, 1, *tpl_shape), align_corners=True)
            warped = grid_sample(mov_t.expand(bc, 1, -1, -1, -1), grid, mode="bilinear", padding_mode="zeros", align_corners=True)
            warped = warped + torch.randn_like(warped) * 0.01
            with inference_context(device):
                preds_all.append(model(warped).float().cpu().numpy())

    preds_np = np.concatenate(preds_all, axis=0)
    preds_nums = np.dot(preds_np, score_nums)
    for k in range(nsim):
        locgrades = get_grade(preds_nums[k][0], preds_np[k])
        gradelist_num.append(locgrades[0])
        gradelist_prob.append(locgrades[1])
        grade_score.append(locgrades[2])

    def most_frequent(lst):
        return max(set(lst), key=lst.count)

    mydf = pd.DataFrame({
        "NumericGrade": gradelist_num,
        "ProbGrade": gradelist_prob,
        "NumericScore": grade_score,
        'grade': most_frequent(gradelist_prob)
    })

    smalldf = pd.DataFrame({
        'gradeLetter':  [mydf['grade'].iloc[0]],
        'gradeNum': [mydf['NumericScore'].mean()]
    }, index=[0])

    return smalldf