let pipe = null;
let transformers = null;
let loading = false;
let generating = false;

const MODEL_ID = "onnx-community/Qwen2.5-0.5B-Instruct";
const LIB_URL = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2";

self.onmessage = async (event) => {
  const data = event.data || {};

  if (data.type === "init") {
    if (pipe) {
      self.postMessage({ type: "ready" });
      return;
    }
    if (loading) return;
    loading = true;
    try {
      self.postMessage({ type: "progress", data: { status: "initiate" } });

      transformers = await import(LIB_URL);

      // Включаем браузерный Cache API: повторное посещение сможет
      // использовать уже загруженные файлы модели, если браузер их не удалил.
      if (transformers.env) {
        transformers.env.useBrowserCache = true;
        transformers.env.allowRemoteModels = true;
        if (transformers.env.backends?.onnx?.wasm) {
          transformers.env.backends.onnx.wasm.numThreads = 1;
          transformers.env.backends.onnx.wasm.proxy = false;
        }
      }

      pipe = await transformers.pipeline("text-generation", MODEL_ID, {
        dtype: "q8",
        device: "wasm",
        progress_callback: (progress) => {
          self.postMessage({ type: "progress", data: progress });
        }
      });

      loading = false;
      self.postMessage({ type: "ready" });
    } catch (error) {
      loading = false;
      pipe = null;
      self.postMessage({
        type: "error",
        phase: "init",
        message: String(error?.message || error)
      });
    }
    return;
  }

  if (data.type === "generate") {
    if (!pipe || !transformers) {
      self.postMessage({ type: "error", phase: "generate", message: "Модель ещё не загружена." });
      return;
    }
    if (generating) {
      self.postMessage({ type: "error", phase: "generate", message: "Предыдущая генерация ещё выполняется." });
      return;
    }

    generating = true;
    try {
      const streamer = new transformers.TextStreamer(pipe.tokenizer, {
        skip_prompt: true,
        skip_special_tokens: true,
        callback_function: (piece) => {
          self.postMessage({ type: "token", piece });
        }
      });

      const output = await pipe(data.messages, {
        max_new_tokens: 160,
        do_sample: true,
        temperature: 0.35,
        top_p: 0.85,
        repetition_penalty: 1.12,
        streamer
      });

      const value = output?.[0]?.generated_text;
      const answer = Array.isArray(value)
        ? (value[value.length - 1]?.content || "")
        : (typeof value === "string" ? value : "");

      self.postMessage({ type: "done", answer });
    } catch (error) {
      self.postMessage({
        type: "error",
        phase: "generate",
        message: String(error?.message || error)
      });
    } finally {
      generating = false;
    }
  }
};
