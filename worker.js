const TRANSFORMERS_URL =
  "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1";

const PRIMARY_MODEL = "onnx-community/Qwen3-1.7B-ONNX";
const SMALL_MODEL = "onnx-community/Qwen3-0.6B-ONNX";

let pipeline = null;
let TextStreamer = null;
let activeModel = null;
let activeDevice = null;
let loadingPromise = null;
let busy = false;

let finalText = "";

const SYSTEM_PROMPT = `
Ты — K-1, искусственный интеллект проекта KaliAI.
Отвечай на русском языке, если пользователь не попросил другой язык.
Будь умным, дружелюбным, внимательным и полезным помощником.
Умей объяснять сложные вещи простыми словами.
Помогай с программированием, математикой, учебой,
технологиями, творчеством и повседневными вопросами.
Не выдумывай факты. Если не знаешь ответ — честно скажи.
Пиши понятно, структурированно и без лишней воды.
`;

function send(type, data = {}) {
  self.postMessage({ type, ...data });
}

function sendError(error) {
  send("error", {
    message: error?.message || String(error),
    text: error?.message || String(error)
  });
}

async function loadLibrary() {
  if (pipeline && TextStreamer) return;

  const transformers = await import(TRANSFORMERS_URL);

  pipeline = transformers.pipeline;
  TextStreamer = transformers.TextStreamer;

  transformers.env.allowRemoteModels = true;
  transformers.env.allowLocalModels = false;
  transformers.env.useBrowserCache = true;
}

async function createModel(modelId, device, dtype) {
  send("status", {
    message: `Загрузка ${modelId}...`
  });

  return await pipeline("text-generation", modelId, {
    device,
    dtype,

    progress_callback: (info) => {
      if (!info) return;

      const percent = Number(info.progress);

      send("progress", {
        model: modelId,
        file: info.file || "",
        status: info.status || "loading",
        progress: Number.isFinite(percent) ? percent : 0,
        message: info.file || "Загрузка модели..."
      });
    }
  });
}

async function ensureModelLoaded() {
  if (activeModel) return;

  if (loadingPromise) {
    await loadingPromise;
    return;
  }

  loadingPromise = (async () => {
    await loadLibrary();

    // 1. Основная модель: Qwen3 1.7B на WebGPU
    try {
      send("status", {
        message: "Запускаю основную модель K-1..."
      });

      const model = await createModel(
        PRIMARY_MODEL,
        "webgpu",
        "q4f16"
      );

      activeModel = model;
      activeDevice = "webgpu";
      activeModelName = PRIMARY_MODEL;

      send("ready", {
        model: PRIMARY_MODEL,
        device: activeDevice,
        message: "K-1 готов!"
      });

      return;
    } catch (error) {
      console.warn("Qwen3 1.7B не запустилась:", error);
      send("status", {
        message: "Переключаюсь на компактную модель..."
      });
    }

    // 2. Запасная модель: Qwen3 0.6B на WebGPU
    try {
      const model = await createModel(
        SMALL_MODEL,
        "webgpu",
        "q4f16"
      );

      activeModel = model;
      activeDevice = "webgpu";
      activeModelName = SMALL_MODEL;

      send("ready", {
        model: SMALL_MODEL,
        device: activeDevice,
        message: "K-1 запущен на компактной модели!"
      });

      return;
    } catch (error) {
      console.warn("WebGPU не запустил запасную модель:", error);
    }

    // 3. Последний вариант: компактная модель на CPU/WASM
    try {
      send("status", {
        message: "Пробую запустить K-1 через CPU..."
      });

      const model = await createModel(
        SMALL_MODEL,
        "wasm",
        "q8"
      );

      activeModel = model;
      activeDevice = "wasm";
      activeModelName = SMALL_MODEL;

      send("ready", {
        model: SMALL_MODEL,
        device: activeDevice,
        message: "K-1 запущен в режиме CPU!"
      });

      return;
    } catch (error) {
      throw new Error(
        "Не удалось запустить ни одну модель. " +
        (error?.message || "")
      );
    }
  })();

  try {
    await loadingPromise;
  } finally {
    loadingPromise = null;
  }
}

let activeModelName = null;

function prepareMessages(messages) {
  const history = Array.isArray(messages)
    ? messages
        .filter(m =>
          m &&
          ["user", "assistant", "system"].includes(m.role) &&
          typeof m.content === "string"
        )
        .slice(-12)
    : [];

  const withoutSystem = history.filter(
    m => m.role !== "system"
  );

  return [
    {
      role: "system",
      content: SYSTEM_PROMPT
    },
    ...withoutSystem
  ];
}

async function generate(messages) {
  if (busy) {
    sendError(new Error("K-1 уже отвечает. Подожди немного."));
    return;
  }

  busy = true;
  finalText = "";

  try {
    await ensureModelLoaded();

    const chat = prepareMessages(messages);

    send("generating", {
      model: activeModelName
    });

    const streamer = new TextStreamer(
      activeModel.tokenizer,
      {
        skip_prompt: true,
        skip_special_tokens: true,

        callback_function: (chunk) => {
          if (!chunk) return;

          finalText += chunk;

          send("token", {
            text: chunk
          });
        }
      }
    );

    const result = await activeModel(chat, {
      max_new_tokens: 384,
      do_sample: true,
      temperature: 0.7,
      top_p: 0.85,
      repetition_penalty: 1.08,
      streamer
    });

    // Если стример не вернул текст, пробуем взять его из результата.
    if (!finalText.trim() && result?.[0]?.generated_text) {
      const generated = result[0].generated_text;

      if (Array.isArray(generated)) {
        const lastMessage = generated[generated.length - 1];
        finalText = lastMessage?.content || "";
      } else if (typeof generated === "string") {
        finalText = generated;
      }
    }

    send("complete", {
      text: finalText.trim(),
      model: activeModelName,
      device: activeDevice
    });

  } catch (error) {
    console.error("K-1 generation error:", error);
    sendError(error);

  } finally {
    busy = false;
  }
}

self.addEventListener("message", async (event) => {
  const data = event.data || {};

  if (data.type === "init") {
    try {
      await ensureModelLoaded();
    } catch (error) {
      sendError(error);
    }

    return;
  }

  if (data.type === "generate") {
    await generate(data.messages || []);
    return;
  }

  if (data.type === "ping") {
    send("pong");
  }
});

send("worker-loaded", {
  message: "K-1 Worker загружен"
});
