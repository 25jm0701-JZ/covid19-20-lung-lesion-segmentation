import torch

from .losses import segmentation_loss


class CapturedStep:
    """Replay one FP16 AdamW step while keeping the optimizer and scaler state live."""

    def __init__(self, model, optimizer, scaler, loss_settings, image, target):
        self.image = torch.empty_like(image, memory_format=torch.channels_last)
        self.target = torch.empty_like(target)
        self.total = torch.zeros((), device=image.device)
        self.graph = torch.cuda.CUDAGraph()
        self.image.copy_(image)
        self.target.copy_(target)
        weights = {key: value.clone() for key, value in model.state_dict().items()}
        moments = {
            parameter: {key: value.clone() for key, value in state.items()}
            for parameter, state in optimizer.state.items()
        }
        scaling = scaler.state_dict()

        def update():
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(dtype=torch.float16, cache_enabled=False):
                logits = model(self.image)
            loss = segmentation_loss(logits, self.target, loss_settings)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            self.total.add_(loss.detach())

        # Algorithm selection, allocator warmup and lazy Adam state creation occur
        # before capture. Restore all numerical state before the first real step.
        stream = torch.cuda.Stream(device=image.device)
        stream.wait_stream(torch.cuda.current_stream(image.device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                update()
        torch.cuda.current_stream(image.device).wait_stream(stream)
        with torch.no_grad():
            for key, parameter in model.state_dict().items():
                parameter.copy_(weights[key])
            for parameter, state in optimizer.state.items():
                for key, value in state.items():
                    if parameter in moments:
                        value.copy_(moments[parameter][key])
                    else:
                        value.zero_()
            scaler.load_state_dict(scaling)
            self.total.zero_()
        with torch.cuda.graph(self.graph, stream=stream):
            update()

    def epoch(self, images, targets):
        self.total.zero_()
        for image, target in zip(images, targets):
            self.image.copy_(image)
            self.target.copy_(target)
            self.graph.replay()
        return self.total.item() / len(images)
