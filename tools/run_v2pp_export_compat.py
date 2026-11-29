#!/usr/bin/env python3
"""Run upstream V2 Pro Plus export with a trace-compatible speed input.

PyTorch tracing does not accept Python floats in example input tuples. The upstream module uses a
float speed argument, so this launcher applies the minimal source-level compatibility adjustment in
memory. The upstream checkout is never modified; the resulting graph still consumes the same value
as a scalar tensor and the final GSVM wrapper retains the stable float option API.
"""

import argparse
import importlib
import linecache
import os
import sys
from pathlib import Path

import torch


def replace_once(source: str, old: str, new: str) -> str:
    if source.count(old) != 1:
        raise RuntimeError(f"Upstream exporter compatibility marker changed: {old!r}")
    return source.replace(old, new)


def _compat_sample(
    logits: "torch.Tensor",
    previous_tokens: "torch.Tensor",
    temperature: float = 1.0,
    top_k: int = 15,
    top_p: float = 1.0,
    repetition_penalty: float = 1.35,
):
    if previous_tokens is not None and repetition_penalty != 1.0:
        previous_tokens = previous_tokens.long()
        score = torch.gather(logits, dim=1, index=previous_tokens)
        score = torch.where(score < 0, score * repetition_penalty, score / repetition_penalty)
        logits.scatter_(dim=1, index=previous_tokens, src=score)
    if top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        cum_probs = torch.cumsum(torch.nn.functional.softmax(sorted_logits, dim=-1), dim=-1)
        sorted_indices_to_remove = cum_probs > top_p
        sorted_indices_to_remove[:, 0] = False
        indices_to_remove = sorted_indices_to_remove.scatter(
            dim=1, index=sorted_indices, src=sorted_indices_to_remove,
        )
        logits = logits.masked_fill(indices_to_remove, -float("Inf"))
    logits = logits / max(temperature, 1e-5)
    if top_k > 0:
        values, _ = torch.topk(logits, min(top_k, logits.size(-1)))
        pivot = values[:, -1].unsqueeze(-1)
        logits = torch.where(logits < pivot, -float("Inf"), logits)
    probs = torch.nn.functional.softmax(logits, dim=-1)
    noise = torch.empty_like(probs).exponential_(1.0)
    index = torch.argmax(probs / noise, dim=-1, keepdim=True).to(dtype=torch.int)
    return index, probs


def compat_stream_source(script: Path) -> str:
    source = script.read_text(encoding="utf-8")
    source = replace_once(
        source,
        "def forward(self, pred_semantic, text_seq, refer, sv_emb=None):",
        "def forward(self, pred_semantic, text_seq, refer, sv_emb=None, speed: Tensor = torch.tensor(1.0)):",
    )
    source = replace_once(
        source,
        '"forward": (y, text_seq, refer, sv_emb),',
        '"forward": (y, text_seq, refer, sv_emb, torch.tensor(1.0, device=y.device)),',
    )
    source = replace_once(
        source,
        "    refer,sv_emb = vits.ref_handle(ref_audio_sr)\n\n    st = time.time()",
        """    refer,sv_emb = vits.ref_handle(ref_audio_sr)

    from safetensors.torch import save_file
    save_file({
        "prompt_semantic": prompts.detach().cpu().contiguous(),
        "prompt_phone_ids": ref_seq.detach().cpu().contiguous(),
        "prompt_bert": ref_bert.detach().cpu().contiguous(),
        "reference_spectrogram": refer.detach().cpu().contiguous(),
        "speaker_embedding": sv_emb.detach().cpu().contiguous(),
    }, f"{output_path}/conditioning.safetensors")

    st = time.time()""",
    )
    source = source.replace(
        "        top_k: int,\n    ) -> tuple[int, Tensor, Tensor, List[Tensor], List[Tensor]]:",
        """        top_k: int,
        temperature: float,
        top_p: float,
        repetition_penalty: float,
    ) -> tuple[int, Tensor, Tensor, List[Tensor], List[Tensor]]:""",
    )
    decode_signature = """        idx: int,  # 记住从1开始 到1500
        top_k: int,
        y_len: int,
        y: Tensor,"""
    if source.count(decode_signature) != 2:
        raise RuntimeError("Upstream stream decoder compatibility markers changed")
    source = source.replace(
        decode_signature,
        """        idx: int,  # 记住从1开始 到1500
        top_k: int,
        temperature: float,
        top_p: float,
        repetition_penalty: float,
        y_len: int,
        y: Tensor,""",
        2,
    )
    if source.count("temperature: float,") != 3:
        raise RuntimeError("Upstream stream sampler compatibility markers changed")
    source = source.replace(
        "stream_t2s.pre_infer(prompts, ref_seq, text_seq, ref_bert, text_bert, top_k)",
        "stream_t2s.pre_infer(prompts, ref_seq, text_seq, ref_bert, text_bert, top_k, 1.0, 1.0, 1.35)",
    )
    source = source.replace(
        "stream_t2s(idx, top_k, y_len, y, xy_pos, k_cache, v_cache)",
        "stream_t2s(idx, top_k, 1.0, 1.0, 1.35, y_len, y, xy_pos, k_cache, v_cache)",
    )
    source = source.replace(
        "logits, y, top_k=top_k, top_p=1, repetition_penalty=1.35, temperature=1.0",
        "logits, y, top_k=top_k, top_p=top_p, repetition_penalty=repetition_penalty, temperature=temperature",
    )
    source = replace_once(
        source,
        """        v_cache: List[Tensor],
    ):
        return self.decode_next_token(idx,top_k,y_len,y,xy_pos,k_cache,v_cache)""",
        """        v_cache: List[Tensor],
    ):
        return self.decode_next_token(idx,top_k,temperature,top_p,repetition_penalty,y_len,y,xy_pos,k_cache,v_cache)""",
    )
    return source.replace(
        "torch.load(gpt_path, weights_only=False)",
        'torch.load(gpt_path, map_location="cpu", weights_only=False)',
    )


def main() -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--upstream-script", required=True, type=Path)
    known, remaining = parser.parse_known_args()
    script = known.upstream_script.resolve()
    source = compat_stream_source(script)
    sys.argv = [str(script), *remaining]
    # The upstream web UI writes a transient weight.json relative to cwd.  Keep the
    # checkout read-only and allow the dispatcher to provide a writable workspace.
    os.chdir(os.environ.get("GSV_EXPORT_CWD", str(script.parents[1])))
    i18n = importlib.import_module("tools.i18n.i18n")
    i18n.I18N_JSON_DIR = str(script.parents[1] / "tools" / "i18n" / "locale")
    export_torch_script = importlib.import_module("export_torch_script")
    export_torch_script.sample = torch.jit.script(_compat_sample)
    ets_path = str(Path(export_torch_script.__file__).resolve())
    ets_source = Path(ets_path).read_text(encoding="utf-8").replace("top_p=1,", "top_p=1.0,")
    linecache.cache[ets_path] = (len(ets_source), None, ets_source.splitlines(True), ets_path)
    namespace = {"__name__": "__main__", "__file__": str(script)}
    linecache.cache[str(script)] = (len(source), None, source.splitlines(True), str(script))
    exec(compile(source, str(script), "exec"), namespace)


if __name__ == "__main__":
    main()
