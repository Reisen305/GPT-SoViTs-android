#!/usr/bin/env python3
"""Refresh sha256 pins in tools/litert/litert-manifest.json.

Device artifacts are read over adb; the JNI pin is taken from the library
actually installed in ai.gsv.mobile, so it matches what nativeLibraryPath()
returns at runtime.
"""

import json
import os
import re
import shlex
import subprocess
from pathlib import Path

APP_ROOT = Path(os.environ.get("APP_ROOT", "/mnt/program/GPT-SoViTs-android"))
MANIFEST = APP_ROOT / "tools" / "litert" / "litert-manifest.json"

DEVICE_FILES = {
    "t2s_prefill_sha256": "/sdcard/models/gs/litert/t2s_int8.tflite",
    "t2s_decode_sha256": "/sdcard/models/gs/litert/t2s_litert.pt",
    "t2s_step_sha256": "/sdcard/models/gs/litert/t2s_step_pos_c502.tflite",
    "conditioning_sha256": "/sdcard/models/gs/litert/prompt_semantic.bin",
}
DEFAULT_VITS_PATH = "/data/local/tmp/litert-cli/vits_litert_export_mask.tflite"
SHA_RE = re.compile(r"^([0-9a-f]{64})\s")


def adb(*args: str) -> str:
    return subprocess.check_output(["adb", *args], text=True).strip()


def remote_sha(path: str) -> str:
    output = adb("shell", "sha256sum", shlex.quote(path))
    match = SHA_RE.match(output)
    if match is None:
        raise RuntimeError(f"unexpected sha256sum output for {path}: {output}")
    return match.group(1)


def installed_jni_sha() -> str:
    apk_line = adb("shell", "pm", "path", "ai.gsv.mobile").splitlines()[0]
    apk_path = apk_line.split(":", 1)[1].strip()
    library_dir = apk_path.rsplit("/", 1)[0]
    library = f"{library_dir}/lib/arm64/libgsv_vits_jni.so"
    output = adb("shell", "su", "-c", f"sha256sum {shlex.quote(library)}")
    match = SHA_RE.match(output)
    if match is None:
        raise RuntimeError(f"unexpected sha256sum output for {library}: {output}")
    return match.group(1)


def main() -> None:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    for key, path in DEVICE_FILES.items():
        manifest[key] = remote_sha(path)
        print(f"{key}: {manifest[key]}  {path}")
    vits_path = manifest.get("vits_model_path", DEFAULT_VITS_PATH)
    manifest["vits_sha256"] = remote_sha(vits_path)
    print(f"vits_sha256: {manifest['vits_sha256']}  {vits_path}")
    for tier in manifest.get("vits_tiers", []):
        tier["sha256"] = remote_sha(tier["path"])
        print(f"tier {tier['semantic_capacity']}: {tier['sha256']}  {tier['path']}")
    manifest["jni_sha256"] = installed_jni_sha()
    print(f"jni_sha256: {manifest['jni_sha256']}  installed ai.gsv.mobile")
    MANIFEST.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"updated {MANIFEST}")


if __name__ == "__main__":
    main()
