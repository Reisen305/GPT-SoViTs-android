#!/usr/bin/env python3
"""Dispatch upstream graph exporters by model family.

The output is an intermediate conversion directory, never an Android-facing API. A later fusion
stage must produce one pipeline.pt accepting UTF-8 text.
"""
from __future__ import annotations
import argparse, os, subprocess, sys
from pathlib import Path
from model_profiles import detect_sovits

def validate_conditioning(output: Path) -> None:
    """Reject reference conditioning whose transcript cannot belong to its audio.

    Prompt semantic tokens come from the reference audio; prompt phones and BERT rows come from
    the reference transcript.  When the transcript is read in the wrong language (for example a
    Japanese reference line parsed as ``all_zh``) the phone sequence collapses to a few tokens.
    The mismatch is invisible to shape checks but makes T2S emit EOS after a few steps, which is
    exactly the 0.5-1 s truncation defect.  Keep the bound loose enough for every real language.
    """
    from safetensors.torch import load_file
    path = output / 'conditioning.safetensors'
    if not path.is_file():
        return
    conditioning = load_file(str(path), device='cpu')
    phones = conditioning['prompt_phone_ids']
    semantics = conditioning['prompt_semantic']
    bert = conditioning['prompt_bert']
    phone_count = int(phones.shape[-1])
    semantic_count = int(semantics.shape[-1])
    bert_rows = int(bert.shape[0])
    if bert_rows != phone_count:
        raise SystemExit(
            f'reference conditioning is inconsistent: {phone_count} phones but {bert_rows} BERT rows'
        )
    if phone_count < 4 or semantic_count > phone_count * 8:
        raise SystemExit(
            'reference transcript does not match the reference audio: '
            f'{semantic_count} semantic tokens vs {phone_count} phones. '
            'Pass the transcript language with --language (default auto) or fix --prompt.'
        )


def run(command: list[str], cwd: Path, env: dict[str,str]) -> None:
    print("Running:", " ".join(command))
    subprocess.run(command, cwd=cwd, env=env, check=True)

def main() -> None:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gpt',required=True,type=Path); p.add_argument('--sovits',required=True,type=Path)
    p.add_argument('--reference',required=True,type=Path); p.add_argument('--prompt',required=True)
    p.add_argument('--vocoder',type=Path,help='V4 HiFi-GAN checkpoint (defaults to the upstream pretrained vocoder)')
    # The reference transcript must be read in the language of the reference audio.  A wrong
    # language silently collapses the transcript into a few phones that no longer match the
    # reference semantic tokens, and T2S then predicts EOS after a handful of steps.
    p.add_argument('--language',default='auto'); p.add_argument('--output',required=True,type=Path)
    p.add_argument('--upstream',type=Path,default=Path('..')); a=p.parse_args()
    upstream=a.upstream.resolve(); python=upstream/'gpt/bin/python'
    # Development checkouts often do not carry the upstream project's private virtualenv.
    # Reuse the interpreter running this dispatcher when that launcher is absent; this keeps
    # conversion reproducible in CI and in the Android workspace without changing the artifact.
    if not python.is_file():
        python=Path(sys.executable)
    output=a.output.resolve(); output.mkdir(parents=True,exist_ok=True)
    profile,lora,_=detect_sovits(a.sovits.resolve())
    if profile.id not in {'v2ProPlus','v4'}:
        raise SystemExit(f'Android scope supports only v2ProPlus and v4, got {profile.id}')
    env=dict(os.environ, is_half='False', version=profile.id, NUMBA_DISABLE_CACHING='1', NUMBA_DISABLE_JIT='1')
    common=[str(python)]
    if profile.cpu_exporter == 'torchscript_stream_pro':
        command=common+[str(Path(__file__).resolve().parent/'run_v2pp_export_compat.py'),
          "--upstream-script",str((upstream/'stream_v2pro.py') if (upstream/'stream_v2pro.py').is_file() else (upstream/'GPT_SoVITS/stream_v2pro.py')),"--gpt_model",str(a.gpt.resolve()),"--sovits_model",str(a.sovits.resolve()),
          "--ref_audio",str(a.reference.resolve()),"--ref_text",a.prompt,"--output_path",str(output),"--device","cpu",
          "--version",profile.id,"--no-half","--lang",a.language]
    elif profile.cpu_exporter == 'torchscript_legacy':
        command=common+["GPT_SoVITS/export_torch_script.py","--gpt_model",str(a.gpt.resolve()),"--sovits_model",str(a.sovits.resolve()),
          "--ref_audio",str(a.reference.resolve()),"--ref_text",a.prompt,"--output_path",str(output),"--device","cpu",
          "--version",profile.id,"--no-half"]
    elif profile.id == 'v4':
        vocoder=(a.vocoder.resolve() if a.vocoder else upstream/'GPT_SoVITS/pretrained_models/gsv-v4-pretrained/vocoder.pth')
        command=common+[str(Path(__file__).resolve().parent/'export_v4_cpu_artifacts.py'),
          '--gpt',str(a.gpt.resolve()),'--sovits',str(a.sovits.resolve()),'--vocoder',str(vocoder),
          '--reference',str(a.reference.resolve()),'--prompt',a.prompt,'--language',a.language,
          '--output',str(output),'--upstream',str(upstream),'--sample-steps','32']
    else:
        raise SystemExit(f'No CPU exporter for {profile.id}')
    # Keep the upstream tree read-only: its web UI exporter writes a transient weight.json
    # relative to the working directory.  Execute from the writable intermediate directory
    # while exposing the upstream checkout on PYTHONPATH for imports.
    # Other upstream modules open pretrained assets relative to cwd at import time.
    # Resolve those paths through a link in the intermediate directory, without
    # copying gigabytes of assets or overwriting the checkout's weight.json.
    assets_link=output/'GPT_SoVITS'
    assets_target=upstream/'GPT_SoVITS'
    if assets_link.is_symlink():
        if assets_link.resolve() != assets_target.resolve():
            raise SystemExit(f'wrong upstream asset link: {assets_link}')
    elif assets_link.exists():
        raise SystemExit(f'output asset path already exists: {assets_link}')
    else:
        assets_link.symlink_to(assets_target, target_is_directory=True)
    # The upstream SV module imports ERes2NetV2 as a top-level module, although it
    # lives in GPT_SoVITS/eres2net. Include that directory for exports launched
    # outside the upstream checkout without modifying any upstream files.
    env['PYTHONPATH']=os.pathsep.join(filter(None, (
        str(upstream), str(upstream/'GPT_SoVITS'), str(upstream/'tools'),
        str(upstream/'GPT_SoVITS/eres2net'), env.get('PYTHONPATH', ''),
    )))
    env['GSV_EXPORT_CWD']=str(output)
    run(command,output,env)
    if profile.id == 'v2ProPlus':
        validate_conditioning(output)
    print(f"Exported {profile.id}; lora={lora}; intermediate={output}")

if __name__=='__main__': main()
