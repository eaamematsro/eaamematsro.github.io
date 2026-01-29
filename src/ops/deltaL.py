def expected_deltaL(norm_g2: float, gHg: float, trHC: float, eta: float, m: int, n: int, wor: bool = True) -> float:
    """
    Compute the expected change in loss (delta L) after a gradient step with learning rate eta,
    given the norm of the gradient squared (norm_g2), the quadratic form of the Hessian and gradient (gHg),
    and the trace of the Hessian times the covariance of the noise (trHC), for a batch size m.
        E[ΔL] = -η ||g||^2 + (η^2 / 2) g^T H g + (η^2 / (2m)) tr(HC)

    Args:
        norm_g2 (float): The squared norm of the gradient.
        gHg (float): The quadratic form of the Hessian and gradient.
        trHC (float): The trace of the Hessian times the covariance of the noise.
        eta (float): The learning rate.
        m (int): The batch size.
        n (int): The total number of samples in the dataset.
        wor (bool): If True, assumes sampling without replacement (default). If False, assumes with replacement.

    Returns:
        float: The expected change in loss (delta L).
    """
    term1 = -eta * norm_g2
    term2 = 0.5 * eta**2 * gHg
    if wor:
        term3 = 0.5 * eta**2 * trHC * (1/m) * (1 - m / n)  # adjust for without-replacement
    else:
        term3 = 0.5 * eta**2 * trHC / m
    return term1 + term2 + term3

def eta_star(norm_g2: float, gHg: float, trHC: float, m: int, n: int, wor: bool = True) -> float:
    """
    Compute the maximal eta that guarantees a decrease in loss (i.e., expected delta L < 0).
        η* = (2 ||g||^2) / (g^T H g + (1/m) tr(HC))
    """
    if wor:
        trHC = trHC * (1 - m / n)  # adjust for without-replacement
    denominator = gHg + (1 / m) * trHC
    if denominator == 0:
        return float("inf")
    return (2 * norm_g2) / denominator
