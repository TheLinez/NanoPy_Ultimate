#include <WiFi.h>
#include <WebServer.h>
#include <Wire.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>
#include <math.h>
#include <string.h>
#include "model_data.h"
#include "vocab_js.h"
#include <Update.h>


const char* WIFI_SSID = "WiFi";
const char* WIFI_PASS = "";

#define MAX_CTX 512
#define OLED_ADDR 0x3C
Adafruit_SSD1306 display(128, 64, &Wire, -1);
WebServer server(80);

typedef struct {
    int dim;
    int hidden_dim;
    int n_layers;
    int n_heads;
    int n_kv_heads;
    int vocab_size;
    int seq_len;
} Config;

typedef struct {
    int8_t* q;
    float* s;
} QuantizedTensor;

typedef struct {
    QuantizedTensor* q_tokens;
    float* token_embedding_table;
    float* rms_att_weight;
    float* rms_ffn_weight;
    QuantizedTensor* wq;
    QuantizedTensor* wk;
    QuantizedTensor* wv;
    QuantizedTensor* wo;
    QuantizedTensor* w1;
    QuantizedTensor* w2;
    QuantizedTensor* w3;
    float* rms_final_weight;
    QuantizedTensor* wcls;
} TransformerWeights;

typedef struct {
    float* x;
    float* xb;
    float* xb2;
    float* hb;
    float* hb2;
    QuantizedTensor xq;
    QuantizedTensor hq;
    float* q;
    float* k;
    float* v;
    float* att;
    float* logits;
    float* key_cache;
    float* value_cache;
} RunState;

Config cfg;
TransformerWeights weights;
RunState state;
int GS = 0;

struct MatmulTaskArgs {
    float* xout;
    QuantizedTensor* x;
    QuantizedTensor* w;
    int n;
    int start_row;
    int end_row;
};

TaskHandle_t worker_handle = NULL;
SemaphoreHandle_t start_sem = NULL;
SemaphoreHandle_t done_sem = NULL;
MatmulTaskArgs worker_args;

void matmul_worker(void* param) {
    while (true) {
        xSemaphoreTake(start_sem, portMAX_DELAY);
        for (int i = worker_args.start_row; i < worker_args.end_row; i++) {
            float val = 0.0f;
            int in = i * worker_args.n;
            for (int j = 0; j <= worker_args.n - GS; j += GS) {
                int32_t ival = 0;
                for (int k = 0; k < GS; k++) {
                    ival += ((int32_t)worker_args.x->q[j + k]) * ((int32_t)worker_args.w->q[in + j + k]);
                }
                val += ((float)ival) * worker_args.w->s[(in + j) / GS] * worker_args.x->s[j / GS];
            }
            worker_args.xout[i] = val;
        }
        xSemaphoreGive(done_sem);
    }
}

void dequantize(QuantizedTensor* qx, float* x, int n) {
    for (int i = 0; i < n; i++) x[i] = qx->q[i] * qx->s[i / GS];
}

void quantize(QuantizedTensor* qx, float* x, int n) {
    int num_groups = n / GS;
    float Q_MAX = 127.0f;
    for (int group = 0; group < num_groups; group++) {
        float wmax = 0.0f;
        for (int i = 0; i < GS; i++) {
            float val = fabsf(x[group * GS + i]);
            if (val > wmax) wmax = val;
        }
        float scale = wmax / Q_MAX;
        qx->s[group] = scale;
        for (int i = 0; i < GS; i++) {
            float quant_value = x[group * GS + i] / scale;
            qx->q[group * GS + i] = (int8_t)roundf(quant_value);
        }
    }
}

QuantizedTensor* init_quantized_tensors(const uint8_t** ptr, int n, int size_each) {
    QuantizedTensor* res = (QuantizedTensor*)malloc(n * sizeof(QuantizedTensor));
    for (int i = 0; i < n; i++) {
        res[i].q = (int8_t*)(*ptr);
        *ptr += size_each;
        res[i].s = (float*)(*ptr);
        *ptr += (size_each / GS) * sizeof(float);
    }
    return res;
}

void load_model() {
    const uint8_t* ptr = model_bin;
    uint32_t magic = *(uint32_t*)ptr; ptr += 4;
    int version = *(int*)ptr; ptr += 4;
    memcpy(&cfg, ptr, sizeof(Config)); ptr += sizeof(Config);
    uint8_t shared_classifier = *(uint8_t*)ptr; ptr += 1;
    GS = *(int*)ptr; ptr += 4;
    ptr = model_bin + 256;

    int head_size = cfg.dim / cfg.n_heads;
    weights.rms_att_weight = (float*)ptr; ptr += cfg.n_layers * cfg.dim * sizeof(float);
    weights.rms_ffn_weight = (float*)ptr; ptr += cfg.n_layers * cfg.dim * sizeof(float);
    weights.rms_final_weight = (float*)ptr; ptr += cfg.dim * sizeof(float);

    weights.q_tokens = init_quantized_tensors(&ptr, 1, cfg.vocab_size * cfg.dim);
    weights.token_embedding_table = (float*)ps_malloc(cfg.vocab_size * cfg.dim * sizeof(float));
    dequantize(weights.q_tokens, weights.token_embedding_table, cfg.vocab_size * cfg.dim);

    weights.wq = init_quantized_tensors(&ptr, cfg.n_layers, cfg.dim * (cfg.n_heads * head_size));
    weights.wk = init_quantized_tensors(&ptr, cfg.n_layers, cfg.dim * (cfg.n_kv_heads * head_size));
    weights.wv = init_quantized_tensors(&ptr, cfg.n_layers, cfg.dim * (cfg.n_kv_heads * head_size));
    weights.wo = init_quantized_tensors(&ptr, cfg.n_layers, (cfg.n_heads * head_size) * cfg.dim);
    weights.w1 = init_quantized_tensors(&ptr, cfg.n_layers, cfg.dim * cfg.hidden_dim);
    weights.w2 = init_quantized_tensors(&ptr, cfg.n_layers, cfg.hidden_dim * cfg.dim);
    weights.w3 = init_quantized_tensors(&ptr, cfg.n_layers, cfg.dim * cfg.hidden_dim);
    weights.wcls = shared_classifier ? weights.q_tokens : init_quantized_tensors(&ptr, 1, cfg.dim * cfg.vocab_size);
}
void malloc_run_state() {
    int kv_dim = (cfg.dim * cfg.n_kv_heads) / cfg.n_heads;
    state.x = (float*)calloc(cfg.dim, sizeof(float));
    state.xb = (float*)calloc(cfg.dim, sizeof(float));
    state.xb2 = (float*)calloc(cfg.dim, sizeof(float));
    state.hb = (float*)calloc(cfg.hidden_dim, sizeof(float));
    state.hb2 = (float*)calloc(cfg.hidden_dim, sizeof(float));
    state.xq.q = (int8_t*)calloc(cfg.dim, sizeof(int8_t));
    state.xq.s = (float*)calloc(cfg.dim / GS, sizeof(float));
    state.hq.q = (int8_t*)calloc(cfg.hidden_dim, sizeof(int8_t));
    state.hq.s = (float*)calloc(cfg.hidden_dim / GS, sizeof(float));
    state.q = (float*)calloc(cfg.dim, sizeof(float));
    state.k = (float*)calloc(kv_dim, sizeof(float));
    state.v = (float*)calloc(kv_dim, sizeof(float));
    state.att = (float*)ps_calloc(cfg.n_heads * MAX_CTX, sizeof(float));
    state.logits = (float*)calloc(cfg.vocab_size, sizeof(float));
    state.key_cache = (float*)ps_calloc(cfg.n_layers * MAX_CTX * kv_dim, sizeof(float));
    state.value_cache = (float*)ps_calloc(cfg.n_layers * MAX_CTX * kv_dim, sizeof(float));
}

void rmsnorm(float* o, float* x, float* weight, int size) {
    float ss = 0.0f;
    for (int j = 0; j < size; j++) ss += x[j] * x[j];
    ss = 1.0f / sqrtf(ss / size + 1e-5f);
    for (int j = 0; j < size; j++) o[j] = weight[j] * (ss * x[j]);
}

void softmax(float* x, int size) {
    float max_val = x[0];
    for (int i = 1; i < size; i++) if (x[i] > max_val) max_val = x[i];
    float sum = 0.0f;
    for (int i = 0; i < size; i++) { x[i] = expf(x[i] - max_val); sum += x[i]; }
    for (int i = 0; i < size; i++) x[i] /= sum;
}

void matmul(float* xout, QuantizedTensor* x, QuantizedTensor* w, int n, int d) {
    int mid = d / 2;
    worker_args = {xout, x, w, n, 0, mid};
    xSemaphoreGive(start_sem);

    for (int i = mid; i < d; i++) {
        float val = 0.0f;
        int in = i * n;
        for (int j = 0; j <= n - GS; j += GS) {
            int32_t ival = 0;
            for (int k = 0; k < GS; k++) {
                ival += ((int32_t)x->q[j + k]) * ((int32_t)w->q[in + j + k]);
            }
            val += ((float)ival) * w->s[(in + j) / GS] * x->s[j / GS];
        }
        xout[i] = val;
    }

    xSemaphoreTake(done_sem, portMAX_DELAY);
}

float* forward(int token, int pos) {
    int dim = cfg.dim;
    int kv_dim = (cfg.dim * cfg.n_kv_heads) / cfg.n_heads;
    int kv_mul = cfg.n_heads / cfg.n_kv_heads;
    int hidden_dim = cfg.hidden_dim;
    int head_size = dim / cfg.n_heads;

    memcpy(state.x, weights.token_embedding_table + token * dim, dim * sizeof(float));

    for (int l = 0; l < cfg.n_layers; l++) {
        rmsnorm(state.xb, state.x, weights.rms_att_weight + l * dim, dim);
        quantize(&state.xq, state.xb, dim);
        matmul(state.q, &state.xq, weights.wq + l, dim, dim);
        matmul(state.k, &state.xq, weights.wk + l, dim, kv_dim);
        matmul(state.v, &state.xq, weights.wv + l, dim, kv_dim);

        for (int i = 0; i < dim; i += 2) {
            int head_dim = i % head_size;
            float freq = 1.0f / powf(10000.0f, head_dim / (float)head_size);
            float val = pos * freq;
            float fcr = cosf(val), fci = sinf(val);
            int rotn = i < kv_dim ? 2 : 1;
            for (int v = 0; v < rotn; v++) {
                float* vec = v == 0 ? state.q : state.k;
                float v0 = vec[i], v1 = vec[i + 1];
                vec[i] = v0 * fcr - v1 * fci;
                vec[i + 1] = v0 * fci + v1 * fcr;
            }
        }

        int loff = l * MAX_CTX * kv_dim;
        memcpy(state.key_cache + loff + pos * kv_dim, state.k, kv_dim * sizeof(float));
        memcpy(state.value_cache + loff + pos * kv_dim, state.v, kv_dim * sizeof(float));

        for (int h = 0; h < cfg.n_heads; h++) {
            float* q = state.q + h * head_size;
            float* att = state.att + h * MAX_CTX;
            for (int t = 0; t <= pos; t++) {
                float* k = state.key_cache + loff + t * kv_dim + (h / kv_mul) * head_size;
                float score = 0.0f;
                for (int i = 0; i < head_size; i++) score += q[i] * k[i];
                att[t] = score / sqrtf(head_size);
            }
            softmax(att, pos + 1);
            float* xb = state.xb + h * head_size;
            memset(xb, 0, head_size * sizeof(float));
            for (int t = 0; t <= pos; t++) {
                float* v = state.value_cache + loff + t * kv_dim + (h / kv_mul) * head_size;
                float a = att[t];
                for (int i = 0; i < head_size; i++) xb[i] += a * v[i];
            }
        }

        quantize(&state.xq, state.xb, dim);
        matmul(state.xb2, &state.xq, weights.wo + l, dim, dim);
        for (int i = 0; i < dim; i++) state.x[i] += state.xb2[i];

        rmsnorm(state.xb, state.x, weights.rms_ffn_weight + l * dim, dim);
        quantize(&state.xq, state.xb, dim);
        matmul(state.hb, &state.xq, weights.w1 + l, dim, hidden_dim);
        matmul(state.hb2, &state.xq, weights.w3 + l, dim, hidden_dim);

        for (int i = 0; i < hidden_dim; i++) {
            float val = state.hb[i];
            val *= (1.0f / (1.0f + expf(-val)));
            val *= state.hb2[i];
            state.hb[i] = val;
        }

        quantize(&state.hq, state.hb, hidden_dim);
        matmul(state.xb, &state.hq, weights.w2 + l, hidden_dim, dim);
        for (int i = 0; i < dim; i++) state.x[i] += state.xb[i];
    }

    rmsnorm(state.x, state.x, weights.rms_final_weight, dim);
    quantize(&state.xq, state.x, dim);
    matmul(state.logits, &state.xq, weights.wcls, dim, cfg.vocab_size);
    return state.logits;
}
int argmax(float* v, int n) {
    int max_i = 0;
    float max_p = v[0];
    for (int i = 1; i < n; i++) {
        if (v[i] > max_p) {
            max_p = v[i];
            max_i = i;
        }
    }
    return max_i;
}

void oled_msg(const char* l1, const char* l2, const char* l3) {
    display.clearDisplay();
    display.setTextSize(1);
    display.setTextColor(SSD1306_WHITE);
    display.setCursor(0, 0);
    display.println("NanoPy-S3 DualCore");
    display.drawLine(0, 10, 128, 10, SSD1306_WHITE);
    display.setCursor(0, 18); display.println(l1);
    display.setCursor(0, 32); display.println(l2);
    display.setCursor(0, 48); display.println(l3);
    display.display();
}

const char INDEX_HTML[] PROGMEM = R"rawliteral(
<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>NanoPy-S3 WiFi AI</title>
<style>
  body { background:#0f172a; color:#f8fafc; font-family:system-ui,sans-serif; margin:0; display:flex; flex-direction:column; height:100vh; }
  header { background:#1e293b; padding:12px 16px; border-bottom:1px solid #334155; font-weight:700; color:#38bdf8; display:flex; justify-content:space-between; align-items:center; }
  header a { color:#94a3b8; text-decoration:none; font-size:13px; border:1px solid #475569; padding:4px 10px; border-radius:8px; }
  #chat { flex:1; overflow-y:auto; padding:16px; display:flex; flex-direction:column; gap:12px; }
  .msg { max-width:88%; padding:12px 14px; border-radius:14px; line-height:1.45; }
  .user { align-self:flex-end; background:#0284c7; color:#fff; }
  .bot { align-self:flex-start; background:#1e293b; border:1px solid #334155; width:100%; box-sizing:border-box; }
  pre { background:#020617; padding:12px; border-radius:8px; overflow-x:auto; color:#4ade80; font-family:monospace; font-size:14px; margin:8px 0 4px; white-space:pre-wrap; }
  .meta { font-size:12px; color:#94a3b8; }
  form { display:flex; padding:12px; background:#1e293b; gap:8px; border-top:1px solid #334155; }
  input { flex:1; background:#0f172a; border:1px solid #334155; color:#fff; padding:12px; border-radius:10px; font-size:16px; outline:none; }
  button { background:#0ea5e9; border:none; color:#fff; font-weight:700; padding:0 18px; border-radius:10px; font-size:16px; cursor:pointer; }
  button:disabled { opacity:0.5; }
</style>
</head>
<body>
<header><span>⚡ NanoPy-S3 Dual-Core</span><a href="/update">⚙️ OTA Прошивка</a></header>
<div id="chat">
  <div class="msg bot">Привет! Я автономная нейросеть на двух ядрах ESP32-S3. Введи задачу (например: <b>Функция вычитания</b>, <b>bubble sort</b> или <b>read json</b>).</div>
</div>
<form id="f">
  <input id="inp" placeholder="Напиши задачу..." autocomplete="off">
  <button id="btn" type="submit">Пуск</button>
</form>
<script>
let VOCAB = [];
fetch('/vocab').then(r => r.json()).then(v => VOCAB = v);

function encode(text) {
  let t = '▁' + text.replace(/ /g, '▁');
  let eot = VOCAB.indexOf('<|endoftext|>');
  if (eot < 0) eot = 3;
  let pieces = VOCAB.map((p, i) => ({p, i})).filter(x => x.i > 3).sort((a, b) => b.p.length - a.p.length);
  let ids = [eot], pos = 0;
  while (pos < t.length) {
    let ok = false;
    for (let item of pieces) {
      if (t.startsWith(item.p, pos)) { ids.push(item.i); pos += item.p.length; ok = true; break; }
    }
    if (!ok) { ids.push(0); pos++; }
  }
  return ids;
}

function decode(ids) {
  let raw = ids.filter(i => i > 3 && i < VOCAB.length).map(i => VOCAB[i]).join('').replace(/▁/g, ' ').trim();
  raw = raw.replace(/\s*(import\s+[\w.,\s]+?)\s*(def\s+)/g, '$1\n$2');
  raw = raw.replace(/\s*(def\s+\w+\()/g, '\n$1');
  raw = raw.replace(/(\)\s*->\s*[^:]+:|\):)\s*("""[^"]*""")/g, '$1\n    $2');
  raw = raw.replace(/("""[^"]*""")\s*/g, '$1\n    ');
  raw = raw.replace(/\s+(while\s+[^:]+:|for\s+[^:]+:|if\s+[^:]+:|elif\s+[^:]+:|else:)/g, '\n    $1');
  return raw.trim();
}

const chat = document.getElementById('chat');
const inp = document.getElementById('inp');
const btn = document.getElementById('btn');

document.getElementById('f').onsubmit = async (e) => {
  e.preventDefault();
  const q = inp.value.trim();
  if (!q || !VOCAB.length) return;
  inp.value = '';
  btn.disabled = true;

  chat.innerHTML += `<div class="msg user">${q}</div>`;
  const botDiv = document.createElement('div');
  botDiv.className = 'msg bot';
  botDiv.innerHTML = `<span class="meta">⏳ Два ядра ESP32-S3 вычисляют матрицы...</span>`;
  chat.appendChild(botDiv);
  chat.scrollTop = chat.scrollHeight;

  const ids = encode(`# ${q}`);
  const res = await fetch('/api?tokens=' + ids.join(','));
  const data = await res.json();
  const code = decode(data.tokens);

  botDiv.innerHTML = `<pre>${code.replace(/</g,'&lt;')}</pre><div class="meta">⏱ ${data.tokens.length} tok │ ${data.tps} tok/s</div>`;
  chat.scrollTop = chat.scrollHeight;
  btn.disabled = false;
};
</script>
</body>
</html>
)rawliteral";
const char OTA_HTML[] PROGMEM = R"rawliteral(
<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>OTA Update — NanoPy-S3</title>
<style>
  body { background:#0f172a; color:#f8fafc; font-family:system-ui,sans-serif; display:flex; flex-direction:column; align-items:center; justify-content:center; height:100vh; margin:0; padding:20px; text-align:center; }
  .box { background:#1e293b; border:1px solid #334155; padding:24px; border-radius:16px; max-width:360px; width:100%; }
  input[type=file] { margin:16px 0; color:#cbd5e1; width:100%; }
  button { background:#0ea5e9; border:none; color:#fff; font-weight:700; padding:12px 20px; border-radius:10px; font-size:16px; width:100%; cursor:pointer; }
  #st { margin-top:14px; font-size:14px; color:#38bdf8; }
</style>
</head>
<body>
<div class="box">
  <h3>⚙️ Прошивка по воздуху (OTA)</h3>
  <p style="font-size:13px;color:#94a3b8;">Выбери скомпилированный файл <b>.bin</b> из Arduino IDE (Скетч → Экспорт бинарного файла)</p>
  <input type="file" id="file" accept=".bin">
  <button onclick="upload()">Загрузить на ESP32-S3</button>
  <div id="st"></div>
</div>
<script>
function upload() {
  const f = document.getElementById('file').files[0];
  if (!f) return;
  const st = document.getElementById('st');
  const xhr = new XMLHttpRequest();
  xhr.upload.onprogress = e => { if (e.lengthComputable) st.innerText = 'Загрузка: ' + Math.round(e.loaded / e.total * 100) + '%'; };
  xhr.onload = () => { st.innerText = xhr.status === 200 ? '✅ Готово! Плата перезагружается...' : '❌ Ошибка прошивки'; if (xhr.status === 200) setTimeout(() => location.href='/', 4000); };
  const fd = new FormData();
  fd.append('update', f);
  xhr.open('POST', '/update');
  xhr.send(fd);
}
</script>
</body>
</html>
)rawliteral";

void handle_root() {
    server.send_P(200, "text/html", INDEX_HTML);
}

void handle_vocab() {
    server.send_P(200, "application/json", VOCAB_JSON);
}

void handle_api() {
    if (!server.hasArg("tokens")) {
        server.send(400, "application/json", "{\"error\":\"no tokens\"}");
        return;
    }
    String raw = server.arg("tokens");
    int prompt_tokens[128];
    int n_prompt = 0;
    int start = 0;
    while (start < raw.length() && n_prompt < 128) {
        int comma = raw.indexOf(',', start);
        if (comma == -1) comma = raw.length();
        prompt_tokens[n_prompt++] = raw.substring(start, comma).toInt();
        start = comma + 1;
    }

    oled_msg("Dual-Core Calc", "Generating...", WiFi.localIP().toString().c_str());

    unsigned long t0 = millis();
    int token = prompt_tokens[0];
    int pos = 0;
    String json_tokens = "[";
    int gen_count = 0;
    int last_tok = -1;
    int repeat_streak = 0;

    while (pos < MAX_CTX - 1) {
        float* logits = forward(token, pos);

        if (pos >= n_prompt - 1) {
            if (last_tok >= 0 && last_tok < cfg.vocab_size) {
                logits[last_tok] -= 1.5f;
            }
        }

        int next_token = (pos < n_prompt - 1) ? prompt_tokens[pos + 1] : argmax(logits, cfg.vocab_size);
        pos++;
        token = next_token;

        if (pos >= n_prompt) {
            if (token == 3) break;
            if (token == last_tok) {
                repeat_streak++;
                if (repeat_streak >= 4) break;
            } else {
                repeat_streak = 0;
            }
            last_tok = token;

            if (gen_count > 0) json_tokens += ",";
            json_tokens += String(token);
            gen_count++;
        }
        if (gen_count % 8 == 0) vTaskDelay(1);
    }

    float dt = (millis() - t0) / 1000.0f;
    float tps = dt > 0 ? gen_count / dt : 0;
    json_tokens += "]";

    char stat_buf[32];
    snprintf(stat_buf, sizeof(stat_buf), "%.1f tok/s", tps);
    oled_msg("Ready!", WiFi.localIP().toString().c_str(), stat_buf);

    String resp = "{\"tokens\":" + json_tokens + ",\"tps\":\"" + String(tps, 1) + "\"}";
    server.send(200, "application/json", resp);
}

void setup() {
    Serial.begin(115200);
    Wire.begin(8, 9);
    display.begin(SSD1306_SWITCHCAPVCC, OLED_ADDR);
    oled_msg("Loading AI...", "Dual-Core OTA", "Please wait");

    start_sem = xSemaphoreCreateBinary();
    done_sem = xSemaphoreCreateBinary();
    xTaskCreatePinnedToCore(matmul_worker, "mm_core0", 4096, NULL, 1, &worker_handle, 0);

    load_model();
    malloc_run_state();

    oled_msg("WiFi Connecting", WIFI_SSID, "...");
    WiFi.mode(WIFI_STA);
    WiFi.begin(WIFI_SSID, WIFI_PASS);
    while (WiFi.status() != WL_CONNECTED) {
        delay(300);
    }

    String ip = WiFi.localIP().toString();
    oled_msg("WiFi + OTA Ready", ip.c_str(), "Open in browser");

    server.on("/", handle_root);
    server.on("/vocab", handle_vocab);
    server.on("/api", handle_api);
    server.on("/update", HTTP_GET, []() {
        server.send_P(200, "text/html", OTA_HTML);
    });
    server.on("/update", HTTP_POST, []() {
        server.send(200, "text/plain", Update.hasError() ? "FAIL" : "OK");
        delay(500);
        ESP.restart();
    }, []() {
        HTTPUpload& upload = server.upload();
        if (upload.status == UPLOAD_FILE_START) {
            oled_msg("OTA Updating...", "Do not unplug!", upload.filename.c_str());
            Update.begin(UPDATE_SIZE_UNKNOWN);
        } else if (upload.status == UPLOAD_FILE_WRITE) {
            Update.write(upload.buf, upload.currentSize);
        } else if (upload.status == UPLOAD_FILE_END) {
            Update.end(true);
        }
    });
    server.begin();
}

void loop() {
    server.handleClient();
}
