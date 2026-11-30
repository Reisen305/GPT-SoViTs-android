#!/usr/bin/env bash
set -euo pipefail

LITERT_ROOT="${LITERT_ROOT:-/mnt/program/LiteRT-src/LiteRT-main}"
APP_ROOT="${APP_ROOT:-/mnt/program/GPT-SoViTs-android}"
BAZEL="${BAZEL:-/home/kehrei/.cache/bazelisk/downloads/sha256/c97f02133adce63f0c28678ac1f21d65fa8255c80429b588aeeba8a1fac6202b/bin/bazel}"
ANDROID_NDK_HOME="${ANDROID_NDK_HOME:-/home/kehrei/android-sdk/ndk/27.0.12077973}"
ANDROID_HOME="${ANDROID_HOME:-/home/kehrei/android-sdk}"
PATCHELF="${PATCHELF:-/home/kehrei/miniconda3/envs/sheetsage2-gpu/bin/patchelf}"
NM="${NM:-$ANDROID_NDK_HOME/toolchains/llvm/prebuilt/linux-x86_64/bin/llvm-nm}"

for executable in "$BAZEL" "$PATCHELF" "$NM"; do
  if [[ ! -x "$executable" ]]; then
    echo "missing executable: $executable" >&2
    exit 2
  fi
done
if [[ ! -d "$LITERT_ROOT" || ! -d "$APP_ROOT" ]]; then
  echo "LITERT_ROOT or APP_ROOT is missing" >&2
  exit 2
fi

export ANDROID_NDK_HOME ANDROID_HOME
cd "$LITERT_ROOT"
"$BAZEL" build --distdir=/tmp/bazel-dist --config=android_arm64 '//litert/tools:gsv_vits_jni'

SOURCE="$LITERT_ROOT/bazel-bin/litert/tools/libgsv_vits_jni.so"
chmod u+w "$SOURCE"
DYNAMIC_SECTION="$(readelf -d "$SOURCE")"
if ! grep -q 'libpytorch_jni.so' <<< "$DYNAMIC_SECTION"; then
  "$PATCHELF" --add-needed libpytorch_jni.so "$SOURCE"
fi

SYMBOLS="$("$NM" -D "$SOURCE")"
for symbol in \
  Java_ai_gsv_mobile_GsvVitsNative_nativeCreateWithSpec \
  Java_ai_gsv_mobile_GsvVitsNative_nativeCreateT2sWithSpec \
  Java_ai_gsv_mobile_GsvVitsNative_nativeLibraryPath; do
  if ! grep -Fq "$symbol" <<< "$SYMBOLS"; then
    echo "built JNI is missing symbol: $symbol" >&2
    exit 3
  fi
done

DEST="$APP_ROOT/app/src/main/jniLibs/arm64-v8a/libgsv_vits_jni.so"
cp "$SOURCE" "$DEST"
sha256sum "$SOURCE" "$DEST"
echo "JNI synced to $DEST"
