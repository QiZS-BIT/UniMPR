import torch


def best_pos_distance(query, pos_vecs):
    num_pos = pos_vecs.shape[0]
    query_copies = query.repeat(int(num_pos), 1)
    diff = ((pos_vecs - query_copies) ** 2).sum(1)
    min_pos, _ = diff.min(0)
    max_pos, _ = diff.max(0)
    return min_pos, max_pos


def triplet_loss(q_vec, pos_vecs, neg_vecs, margin, use_min=False, lazy=False, ignore_zero_loss=False):
    min_pos, max_pos = best_pos_distance(q_vec, pos_vecs)
    positive = min_pos if use_min else max_pos

    num_neg = neg_vecs.shape[0]
    query_copies = q_vec.repeat(int(num_neg), 1)
    positive = positive.view(-1, 1).repeat(int(num_neg), 1)

    loss = margin + positive - ((neg_vecs - query_copies) ** 2).sum(1).unsqueeze(1)
    loss = loss.clamp(min=0.0)
    if lazy:
        loss = loss.max(0)[0]
    else:
        loss = loss.sum(0) / num_neg
    if ignore_zero_loss:
        hard_triplets = torch.gt(loss, 1e-16).float()
        num_hard_triplets = torch.sum(hard_triplets)
        loss = loss.sum() / (num_hard_triplets + 1e-16)
    return loss
