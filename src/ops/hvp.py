import torch
from typing import Iterable

def hvp(loss_fn, model, batch, vector: torch.Tensor) -> torch.Tensor:
    """Compute the Hessian-vector product using Pearlmutter's method.

    Args:
        loss_fn: A callable that takes (model, batch) and returns a scalar loss.
        model: The neural network model (nn.Module).
        batch: The input batch for the loss function.
        vector: A 1D tensor representing the vector to multiply with the Hessian.

    Returns:
        A tensor representing the Hessian-vector product.
    """
    # First, compute the gradient
    x, y = batch
    loss = loss_fn(model(x), y)
    grads = torch.autograd.grad(loss, model.parameters(), create_graph=True)
    
    # Flatten the gradients into a single vector
    grad_flat = torch.cat([g.flatten() for g in grads if g is not None])
    assert grad_flat.shape == vector.shape, f"Gradient shape {grad_flat.shape} and vector shape {vector.shape} do not match"

    # Compute the Hessian-vector product
    Hv_tensors = torch.autograd.grad(grad_flat, model.parameters(),
                                      grad_outputs=vector, retain_graph=False)

    return torch.cat([g.flatten() for g in Hv_tensors if g is not None])

def gT_H_g(loss_fn, model, batch, grad_flat: torch.Tensor) -> float:
    """Compute the quadratic form g^T H g.

    Args:
        loss_fn: A callable that takes (model, batch) and returns a scalar loss.
        model: The neural network model (nn.Module).
        batch: The input batch for the loss function.
        grad_flat: A 1D tensor representing the flattened gradient vector g.
    Returns:
        A scalar representing the quadratic form g^T H g.
    """
    Hv = hvp(loss_fn, model, batch, grad_flat)
    return float(torch.dot(grad_flat, Hv).item())
