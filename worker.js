let generator = null;
let loading = false;
let generating = false;
let pipeline = null;
let TextStreamer = null;

const MODELS = {
  qwen3: {
    id: "onnx-community/Qwen3-4B-ONNX",
    revision: "21d7994e6b4736786dce45b3eef15dd58304e4b3",
    device: "webgpu",
    dtype: "q4f16",
    externalData: 2,
    name: "Qwen3-4B"
  },

  qwen25: {
    id: "onnx-community/Qwen2.5-0.5B-Instruct",
    device: "wasm",
    dtype: "q8",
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

async function loadLibrary() {
  if (pipeline && TextStreamer) return;

  send("status", {
    message: "Подключаем библиотеку Transformers.js..."
  });

  const library = await import(
    "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1"
  );

  pipeline = library.pipeline;
  TextStreamer = library.TextStreamer;

  if (!pipeline || !TextStreamer) {
    throw new Error("Не удалось подключить Transformers.js.");
  }

  library.env.allowRemoteModels = true;
  library.env.allowLocalModels = false;
  library.env.useBrowserCache = true;

  library.env.backends.onnx.wasm.numThreads = 1;
  library.env.backends.onnx.wasm.proxy = false;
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
      message: "Подготавливаем " + config.name + "..."
    });

    await loadLibrary();

    if (config.device === "webgpu") {
      if (!self.navigator?.gpu) {
        throw new Error(
          "WebGPU не поддерживается этим браузером."
        );
      }

      const adapter = await self.navigator.gpu.requestAdapter();

      if (!adapter) {
        throw new Error(
          "Не удалось получить WebGPU-адаптер."
        );
      }

      send("status", {
        message: "WebGPU доступен. Начинаем загрузку Qwen3-4B..."
      });
    }

    const options = {
      device: config.device,
      dtype: config.dtype,

      progress_callback: (info) => {
        if (info.status === "progress_total") {
          send("progress", {
            progress: Math.round(info.progress || 0),
            file: "Общая загрузка модели"
          });
        }

        if (info.status === "progress") {
          send("progress", {
            progress: Math.round(info.progress || 0),
            file: info.file || "Файл модели"
          });
        }

        if (info.status === "initiate") {
          send("status", {
            message: "Загрузка: " + (info.file || "файл модели")
          });
        }
      }
    };

    if (config.revision) {
      options.revision = config.revision;
    }

    if (config.externalData) {
      options.use_external_data_format = config.externalData;
    }

    send("status", {
      message: "Загружаем файлы нейросети. Это может занять время..."
    });

    generator = await pipeline(
      "text-generation",
      config.id,
      options
    );

    send("progress", {
      progress: 100,
      file: "Модель загружена"
    });

    send("ready", {
      model: config.name
    });

  } catch (error) {
    generator = null;
    sendError(error);

  } finally {
    loading = false;
  }
}

async function generate(messages) {
  if (!generator) {
    sendError(new Error("Сначала загрузи модель."));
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
          "Ты универсальный помощник. " +
          "Отвечай на русском языке, если пользователь не попросил другой язык. " +
          "Будь дружелюбным, точным и полезным. " +
          "Не выдумывай факты. " +
          "Объясняй сложные вещи простыми словами."
      },
      ...messages
    ];

    const streamer = new TextStreamer(generator.tokenizer, {
      skip_prompt: true,
      skip_special_tokens: true,

      callback_function: (text) => {
        if (text) {
          send("token", { text });
        }
      }
    });

    await generator(conversation, {
      max_new_tokens: 256,
      temperature: 0.7,
      top_p: 0.8,
      top_k: 20,
      repetition_penalty: 1.05,
      do_sample: true,
      streamer
    });

    send("complete");

  } catch (error) {
    sendError(error);

  } finally {
    generating = false;
  }
}

self.onmessage = async (event) => {
  const data = event.data || {};

  try {
    if (data.type === "init") {
      await initialize(data.model);
    }

    if (data.type === "generate") {
      await generate(data.messages || []);
    }

  } catch (error) {
    sendError(error);
  }
};

self.onerror = (event) => {
  sendError(new Error(
    event.message || "Внутренняя ошибка Worker."
  ));
};
