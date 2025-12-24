     if self.radon_type:
            radon_values =[]
            for i, path in enumerate(frame_paths):
                img_path = os.path.join(frames_folder, path)
                gray = cv2.cvtColor(cv2.resize(cv2.imread(img_path), (224, 224)), cv2.COLOR_BGR2GRAY)
                radon_values.append(self.get_radon_values_from_sinogram(os.path.join(frames_folder,path),gray))
            radon_values_tensor=torch.stack(radon_values)
            return frames_tensor, radon_values_tensor, label, patient_zone_id    
def get_radon_values_from_sinogram(self, path, gray):
        sinogram_path = path.replace(self.data_set_name, self.data_set_name+'_Radon')
        a_peaks = get_peaks(sinogram_path=sinogram_path, angle_min=80, angle_max=100, top_k=2, threshold=0.75)
        y_cut_value = get_cut_y_value(a_peaks, gray)
        if self.radon_type == 1:
            b_peaks = get_peaks(sinogram_path=sinogram_path, angle_min=130, angle_max=230, top_k=2, threshold=0.55)
            return get_highest_five_lines(b_peaks, y_cut_value, gray)
        elif self.radon_type == 2:
            intensities = get_mean_line_intensitie_across_angles(sinogram_path, gray,y_cut_value,angle_min=130, angle_max=230)
            return intensities


def get_mean_line_intensitie_across_angles(sinogram_path, gray,y_cut_value, angle_min, angle_max,):
    S = cv2.imread(sinogram_path, cv2.IMREAD_GRAYSCALE)
    n_angles = S.shape[1]
    theta = np.linspace(0., 360., n_angles, endpoint=False)
    mask = (theta >= angle_min) & (theta <= angle_max)
    Ssub = S[:, mask]
    thetas = theta[mask]

    rho_idx = np.argmax(Ssub, axis=0)   #get the hghest intensity for each angle
    vals    = Ssub[rho_idx, np.arange(Ssub.shape[1])].astype(np.float32) / 255.0 # optional i dont need them now
    peaks = np.stack([rho_idx.astype(np.float32), thetas.astype(np.float32), vals], axis=1)

    h, w = gray.shape[:2]
    center = (w / 2.0, h / 2.0)
    bin_data = {}
    line_intensities_mean = []
    for rho, theta_deg, val in peaks:
        theta_deg_adj = 360.0 - float(theta_deg)
        theta = np.deg2rad(theta_deg_adj)
        a, b = np.cos(theta), np.sin(theta)

        rho_shifted = float(rho) - (h / 2.0)

        x0 = a * rho_shifted + center[0]
        y0 = b * rho_shifted + center[1]

        pt1 = (int(round(x0 + 1000 * (-b))), int(round(y0 + 1000 * (a))))
        pt2 = (int(round(x0 - 1000 * (-b))), int(round(y0 - 1000 * (a))))

        # 1px mask along the line
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.line(mask, pt1, pt2, 255, thickness=1)

        # Keep only pixels at/under the cut line if requested
        if y_cut_value is not None:
            below_mask = np.zeros_like(mask, dtype=np.uint8)
            below_mask[int(y_cut_value):, :] = 1
            mask = (((mask == 255) & (below_mask == 1)) * 255).astype(np.uint8)

        # Mean intensity on that line
        sel = (mask == 255)
        if np.any(sel):
            line_intensity_mean = float(np.mean(gray[sel]))
        else:
            line_intensity_mean = float(0)  # no pixels intersected
        line_intensities_mean.append(line_intensity_mean)

    return torch.tensor(line_intensities_mean)

def _fixed_len_tensor(vals: List[float], length: int, fill: float = 0) -> torch.Tensor:
    """Pad or truncate a list to a fixed length and return a float32 tensor. if i get less than 5 max lines i return 0s instead"""
    if len(vals) < length:
        vals = vals + [fill] * (length - len(vals))
    else:
        vals = vals[:length]
    return torch.tensor(vals, dtype=torch.float32)

def get_highest_five_lines(b_peaks, y_cut_value, gray, max_lines=5, bin_deg=5):
    bin_data = {}
    h, w = gray.shape[:2]
    center = (w // 2, h // 2)
    for rho, theta_deg, val in b_peaks:
        theta_deg = 360-theta_deg
        theta = np.deg2rad(theta_deg)
        a, b = np.cos(theta), np.sin(theta)
        rho_shifted = rho - (h / 2)

        x0 = a * rho_shifted + center[0]
        y0 = b * rho_shifted + center[1]
        pt1 = (int(x0 + 1000 * (-b)), int(y0 + 1000 * (a)))
        pt2 = (int(x0 - 1000 * (-b)), int(y0 - 1000 * (a)))
        
        # calculate mean intensity across that line.
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.line(mask, pt1, pt2, 255, thickness=1)

        below_mask = np.zeros_like(mask, dtype=np.uint8)
        below_mask[y_cut_value:, :] = 1
        mask = (((mask == 255) & (below_mask == 1)) * 255).astype(np.uint8)
        
        # line_intensity_mean = np.mean(gray[mask == 255])
        if np.any(mask == 255):
            line_intensity_mean = np.mean(gray[mask == 255])
        else:
            line_intensity_mean = 0.0
        theta_mod = theta_deg % 180.0
        bin_idx = int(theta_mod // bin_deg)
        bin_data.setdefault(bin_idx, []).append((line_intensity_mean, theta_deg))

    if not bin_data:
        return _fixed_len_tensor([0] * (2 * max_lines), 2 * max_lines)

    # compute mean intensity per bin, keep best line in that bin
    bin_results = []
    for bin_idx, vals in bin_data.items():
        mean_val = np.mean([v[0] for v in vals])  # average intensity in this bin
        best_line_intensity, best_theta = max(vals, key=lambda x: x[0])  # highest-intensity line in this bin
        # convert back to orig value
        best_theta = 360 - best_theta
        bin_results.append((mean_val, best_theta))

    bin_results.sort(key=lambda x: x[0], reverse=True)
    return_intensity = []
    return_degree = []
    for i, (mean_val, best_theta) in enumerate(bin_results[:max_lines]):
        return_intensity.append(mean_val)
        return_degree.append(best_theta)
    return_intensity = _fixed_len_tensor(return_intensity, max_lines)
    return_intensity = (return_intensity - (55.59) ) / 27.82

    return_degree = _fixed_len_tensor(return_degree, max_lines, fill = 180)
    return_degree = (return_degree - 130) / (230 - 130)

    
    return torch.cat((return_intensity, return_degree), dim=0)
        
def get_cut_y_value(a_peaks, gray, y_deg=5):
    # get all lines that are in y-bin rang e and return the y value with the more sum intenities of the pixels across the lines in that bin
    bin_data = {}
    h, w = gray.shape[:2]
    center = (w // 2, h // 2)
    for rho, theta_deg, val in a_peaks:
        theta_deg = 360-theta_deg
        theta = np.deg2rad(theta_deg)
        a, b = np.cos(theta), np.sin(theta)
        rho_shifted = rho - (h / 2)
        x0 = a * rho_shifted + center[0]
        y0 = b * rho_shifted + center[1]
        pt1 = (int(x0 + 1000 * (-b)), int(y0 + 1000 * (a)))
        pt2 = (int(x0 - 1000 * (-b)), int(y0 - 1000 * (a)))
    
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.line(mask, pt1, pt2, 255, thickness=1)
        line_intensity_mean = np.mean(gray[mask == 255])
        mid_y = int((pt1[1] + pt2[1]) / 2)
        bin_idx = int(mid_y // y_deg)
        bin_data.setdefault(bin_idx, []).append((line_intensity_mean, pt1, pt2, mid_y))
    
    if not bin_data:
        return h // 2

    highest_sum_val = -1
    best_cut_y = -1
    for bin_idx, vals in bin_data.items():
        sum_val = np.sum([v[0] for v in vals])  # sum of mean line intensities in this bin
        best_mid_y = int(np.mean([v[-1] for v in vals]))
        if sum_val > highest_sum_val:
            highest_sum_val = sum_val
            best_cut_y = best_mid_y
    return best_cut_y

def get_peaks(sinogram_path, angle_min=130, angle_max=230, top_k=1, threshold=0.75):
    # get top k lines for each angle if its more than a specific threshold
    S = cv2.imread(sinogram_path, cv2.IMREAD_GRAYSCALE)  # (rho_bins, n_angles)
    try:
        n_angles = S.shape[1]
    except Exception as e:
        print("error in ", sinogram_path)
    theta = np.linspace(0., 360., n_angles, endpoint=False)

    mask = (theta >= angle_min) & (theta <= angle_max)
    Ssub = S[:, mask]
    thetas = theta[mask]
    peaks = []
    for i, ang in enumerate(thetas):
        col = Ssub[:, i]
        idxs = np.argsort(col)[-top_k:][::-1]
        vals = (col[idxs].astype(np.float32) / 255.0)
        keep = vals >= threshold
        for r, v in zip(idxs[keep], vals[keep]):
            peaks.append((int(r), float(ang), float(v)))
    return np.array(peaks, dtype=np.float32) if peaks else np.empty((0,3), np.float32)


def collate_videos(batch):

    """
    batch: list of (video[T,C,H,W], label, video_id)
    Returns:
        videos_padded: (B, T_max, C, H, W) (tensor)
        lengths: (B,) number of valid frames per video (tensor)
        labels: (B,) (tensor)
        attn_mask: (B, T_max) with 1 for valid frames and 0 for padded (tensor)
        ids: list of video_ids (len B) (list)
    """
    radon = False
    if len(batch[0]) == 4:
        radon = True
        # print("change here when wanting to use radon")
        # videos, labels, ids, chosen_frames = zip(*batch)
        videos, radon_values, labels, ids = zip(*batch)  # lists/tuples
    else:
        videos, labels, ids = zip(*batch)  # lists/tuples

    lengths = torch.tensor([v.size(0) for v in videos], dtype=torch.long)
    # pad along time (dim=0) and put batch first
    videos_padded = pad_sequence(videos, batch_first=True)  # (B, T_max, C, H, W)
    T_max = videos_padded.size(1)

    # attention mask: 1 for real frames, 0 for padded
    attn_mask = torch.arange(T_max).unsqueeze(0) < lengths.unsqueeze(1)  # (B,T_max)
    attn_mask = attn_mask.to(torch.bool)

    labels = torch.tensor(labels, dtype=torch.long)

    if radon:
        radon_values_padded =  pad_sequence(radon_values, batch_first=True)
        return videos_padded, lengths, labels, attn_mask, list(ids), radon_values_padded
        # Change the commented to when you anted to return the chosen frames
        # return videos_padded, lengths, labels, attn_mask, list(ids), chosen_frames
    return videos_padded, lengths, labels, attn_mask, list(ids)





#  MODEL SIDE:
        elif cfg["model"] == 'transformer_with_radon':
            model = HicoTransfromerRadon(
                state_dict_path=cfg["state_dict_path"],
                embedding_dim=cfg["embedding_dim"],
                num_classes=cfg["num_classes"],
                nhead=cfg["nhead"],
                num_layers=cfg["num_layers"],
                dim_feedforward=cfg["dim_feedforward"],
                dropout=cfg["dropout"],
                freeze_image_encoder = cfg["freeze_backbone"],
                backbone=cfg['backbone'],
                add_new_dropout_layer=cfg["add_new_dropout_layer"],
                p_proj=cfg["p_proj_dropout"],
                p_cat=cfg["p_cat_dropout"],
                radon_type=cfg["add_radon"],
                use_separate_transformer=cfg["use_separate_transformer"],
                average_and_concat=cfg["average_and_concat"]
            )