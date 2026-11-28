import { pipeline, env } from
  "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2";

env.allowRemoteModels = true;
env.allowLocalModels = false;
env.useBrowserCache = true;

let generator = null;
let loading = false;
let generating = false;

const MODELS = {
  qwen3: {
    id: id: "onnx-community/Qwen3-4B-ONNX",,
    dtype: "q4f16",
    device: "webgpu",
    name: "Qwen3-4B"
  },

  qwen25: {
    id: "onnx-community/Qwen2.5-0.5B-Instruct",
    dtype: "q4",
    device: "webgpu",
    name: "Qwen2.5-0.5B"
  }
};

function send(type, data = {}) {
  self.postMessage({ type, ...data });
}

function sendError(error) {
  send("error", {
    message: error?.message || String(error)
  });
}

async function initialize(modelKey) {
  if (loading) return;

  loading = true;
  generator = null;

  try {
    const config = MODELS[modelKey];

    if (!config) {
      throw new Error("Неизвестная модель: " + modelKey);
    }

    send("status", {
      message: "Проверяем поддержку WebGPU..."
    });

    if (!self.navigator?.gpu) {
      throw new Error(
        "WebGPU недоступен. Попробуй Chrome с поддержкой WebGPU или выбери другое устройство."
      );
    }

    const adapter = await self.navigator.gpu.requestAdapter();

    if (!adapter) {
      throw new Error(
        "Не удалось получить WebGPU-адаптер. Возможно, устройство не поддерживает запуск модели."
      );
    }

    send("status", {
      message: "WebGPU доступен. Загружаем " + config.name + "..."
    });

    generator = await pipeline(
      "text-generation",
      config.id,
      {
        device: config.device,
        dtype: config.dtype,
        progress_callback: (progress) => {
          if (progress.status === "progress") {
            send("progress", {
              progress: progress.progress || 0,
              file: progress.file || "Файл модели"
            });
          } else {
            send("status", {
              message: progress.status || "Подготовка модели..."
            });
          }
        }
      }
    );

    send("progress", {
      progress: 100,
      file: "Модель загружена"
    });

    send("ready", {
      model: config.name
    });

  } catch (error) {
    sendError(error);
  } finally {
    loading = false;
  }
}

async function generate(messages) {
  if (!generator) {
    sendError(new Error("Модель ещё не загружена."));
    return;
  }

  if (generating) return;

  generating = true;

  try {
    const conversation = [
      {
        role: "system",
        content:
          "Ты K-1 — искусственный интеллект KaliAI. " +
          "Отвечай на русском языке, если пользователь не просит другой язык. " +
          "Будь полезным, точным и дружелюбным. " +
          "Если не знаешь ответ, честно скажи об этом. " +
          "Объясняй сложные вещи понятным языком."
      },
      ...messages
    ];

    const result = await generator(conversation, {
      max_new_tokens: 256,
      temperature: 0.7,
      top_p: 0.8,
      top_k: 20,
      repetition_penalty: 1.05,
      do_sample: true
    });

    const answer =
      result?.[0]?.generated_text?.at(-1)?.content ||
      result?.[0]?.generated_text ||
      "";

    const text = typeof answer === "string"
      ? answer
      : JSON.stringify(answer);

    send("token", { text });
    send("complete", { text });

  } catch (error) {
    sendError(error);
  } finally {
    generating = false;
  }
}

self.onmessage = async (event) => {
  const data = event.data || {};

  if (data.type === "init") {
    await initialize(data.model);
  }

  if (data.type === "generate") {
    await generate(data.messages || []);
  }
};
