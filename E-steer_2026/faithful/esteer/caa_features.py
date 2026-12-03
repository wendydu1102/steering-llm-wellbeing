"""Residual pooling for the CAA project component."""
import torch

from .features import FRAME


@torch.no_grad()
def task_activation_means(bundle, label, tasks, batch_size):
    """Average residual activations over task tokens using the replication prompt frame."""
    out = []
    for s in range(0, len(tasks), batch_size):
        chunk = tasks[s:s + batch_size]
        chats = [bundle.chat_text(FRAME.format(label=label, task=t)) for t in chunk]
        spans = []
        for chat, t in zip(chats, chunk):
            a = chat.rfind(t)
            if a < 0:
                raise RuntimeError("task text not found verbatim in the chat-templated prompt; "
                                   "the chat template altered it, so task-token spans cannot be located")
            spans.append((a, a + len(t)))
        h, enc, offsets = bundle.block_outputs(chats)
        attn = enc["attention_mask"].bool()
        for b, (a, z) in enumerate(spans):
            sel = attn[b] & (offsets[b, :, 0] >= a) & (offsets[b, :, 1] <= z) & (offsets[b, :, 1] > offsets[b, :, 0])
            if not sel.any():
                raise RuntimeError("no task tokens located; chat template/offset mismatch")
            tokens = h[b][sel.to(h.device)]
            values = tokens.float()
            out.append(values.mean(0).cpu().float())
    return torch.stack(out)
