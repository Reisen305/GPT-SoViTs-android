#include <jni.h>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "mecab.h"
#include "njd.h"
#include "jpcommon.h"
#include "text2mecab.h"
#include "mecab2njd.h"
#include "njd_set_pronunciation.h"
#include "njd_set_digit.h"
#include "njd_set_accent_phrase.h"
#include "njd_set_accent_type.h"
#include "njd_set_unvoiced_vowel.h"
#include "njd_set_long_vowel.h"
#include "njd2jpcommon.h"

namespace {

struct OjtHandle {
    Mecab mecab;
    NJD njd;
    JPCommon jpcommon;
    std::mutex mutex;
};

void Throw(JNIEnv* env, const char* message) {
    jclass cls = env->FindClass("java/lang/RuntimeException");
    if (cls != nullptr) env->ThrowNew(cls, message);
}

OjtHandle* AsHandle(jlong value) {
    return reinterpret_cast<OjtHandle*>(value);
}

std::string JString(JNIEnv* env, jstring value) {
    const char* chars = env->GetStringUTFChars(value, nullptr);
    std::string result(chars == nullptr ? "" : chars);
    if (chars != nullptr) env->ReleaseStringUTFChars(value, chars);
    return result;
}

}  // namespace

extern "C" {

JNIEXPORT jlong JNICALL Java_ai_gsv_mobile_OpenJTalkNative_create(
    JNIEnv* env, jobject, jstring dict_dir) {
    auto* handle = new OjtHandle();
    Mecab_initialize(&handle->mecab);
    NJD_initialize(&handle->njd);
    JPCommon_initialize(&handle->jpcommon);
    std::string dir = JString(env, dict_dir);
    if (Mecab_load(&handle->mecab, dir.c_str()) != TRUE) {
        Mecab_clear(&handle->mecab);
        NJD_clear(&handle->njd);
        JPCommon_clear(&handle->jpcommon);
        delete handle;
        Throw(env, "OpenJTalk Mecab_load failed");
        return 0;
    }
    return reinterpret_cast<jlong>(handle);
}

JNIEXPORT jobjectArray JNICALL Java_ai_gsv_mobile_OpenJTalkNative_extractLabels(
    JNIEnv* env, jobject, jlong value, jbyteArray text_utf8) {
    auto* handle = AsHandle(value);
    if (handle == nullptr) {
        Throw(env, "null OpenJTalk handle");
        return nullptr;
    }
    const jsize length = env->GetArrayLength(text_utf8);
    std::vector<char> text(static_cast<size_t>(length) + 1);
    env->GetByteArrayRegion(text_utf8, 0, length, reinterpret_cast<jbyte*>(text.data()));
    text[static_cast<size_t>(length)] = '\0';

    std::lock_guard<std::mutex> lock(handle->mutex);
    try {
        std::vector<char> buffer(text.size() * 4 + 1024);
        text2mecab(buffer.data(), text.data());
        Mecab_refresh(&handle->mecab);
        Mecab_analysis(&handle->mecab, buffer.data());
        NJD_refresh(&handle->njd);
        mecab2njd(&handle->njd, Mecab_get_feature(&handle->mecab), Mecab_get_size(&handle->mecab));
        njd_set_pronunciation(&handle->njd);
        njd_set_digit(&handle->njd);
        njd_set_accent_phrase(&handle->njd);
        njd_set_accent_type(&handle->njd);
        njd_set_unvoiced_vowel(&handle->njd);
        njd_set_long_vowel(&handle->njd);
        JPCommon_refresh(&handle->jpcommon);
        njd2jpcommon(&handle->jpcommon, &handle->njd);
        JPCommon_make_label(&handle->jpcommon);
        const int count = JPCommon_get_label_size(&handle->jpcommon);
        char** labels = JPCommon_get_label_feature(&handle->jpcommon);
        jclass string_class = env->FindClass("java/lang/String");
        jobjectArray result = env->NewObjectArray(count, string_class, nullptr);
        for (int i = 0; i < count; ++i) {
            jstring item = env->NewStringUTF(labels[i]);
            env->SetObjectArrayElement(result, i, item);
            env->DeleteLocalRef(item);
        }
        return result;
    } catch (const std::exception& error) {
        Throw(env, error.what());
        return nullptr;
    }
}

JNIEXPORT void JNICALL Java_ai_gsv_mobile_OpenJTalkNative_destroy(
    JNIEnv*, jobject, jlong value) {
    auto* handle = AsHandle(value);
    if (handle == nullptr) return;
    Mecab_clear(&handle->mecab);
    NJD_clear(&handle->njd);
    JPCommon_clear(&handle->jpcommon);
    delete handle;
}

}  // extern "C"
