def initialize(coefficient):
    import torch

    n, width = coefficient.shape
    if width % 30:
        raise RuntimeError("Expected ten channels and three fields per temporal basis")
    basis = width // 30
    if basis <= 17:
        raise RuntimeError("Memory route requires more than seventeen temporal bases")
    value = coefficient.reshape(n, 10, 3, basis)
    if bool((value[:, :, 0] != 0).any()):
        raise RuntimeError("Coarse/fine initialization is permitted only at zero-weight step0")
    with torch.no_grad():
        value[:, :, 1, :17] = torch.linspace(0.0, 1.0, 17, device="cpu").to(value.device)
        value[:, :, 1, 17:] = torch.linspace(0.0, 1.0, basis - 17, device="cpu").to(value.device)
        value[:, :, 2, :17] = 0.15
        value[:, :, 2, 17:] = 0.01
