import torch

def KL_div_posterior_loss(pred_means, pred_pred_sigmass, truths):

    residuals_sq = (pred_means - truths) ** 2

    loss_terms = residuals_sq / (pred_pred_sigmass ** 2)
    loss_sum = torch.sum(loss_terms, dim=1)

    log_pred_sigmas_terms = torch.sum(torch.log(pred_pred_sigmass ** 2), dim=1)
    loss = torch.mean(loss_sum + log_pred_sigmas_terms)

    return loss