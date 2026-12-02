const get = id => document.getElementById(id);
const step = get("step");
const settings = get("settings");
let frames = [];
let active;
let revision = 0;

function updateStep() {
    if (!active || !frames.length) return;
    const index = Number(step.value);
    const percent = (index * 10) + "%";
    get("current").src = frames[index];
    get("mixValue").textContent = percent;
    get("percent").textContent = percent;
    for (const [i, button] of Array.from(get("strip").children).entries()) {
        button.setAttribute("aria-pressed", String(i === index));
    }
    for (const [id, type] of [["savePng", "png"], ["saveGif", "gif"]]) {
        const link = get(id);
        const query = new URLSearchParams({...active, step: index, type});
        link.href = "/api/export?" + query;
        link.download = "";
        link.setAttribute("aria-disabled", "false");
    }
}

async function generate() {
    if (!settings.reportValidity()) return;
    const request = ++revision;
    const [run, epoch] = get("epoch").value.split(":");
    const params = {run, epoch, a: get("seedA").value, b: get("seedB").value};
    get("status").textContent = "모델에서 얼굴을 생성하는 중…";
    try {
        const response = await fetch("/api/strip?" + new URLSearchParams(params));
        const result = await response.json();
        if (request !== revision) return;
        if (!response.ok) throw new Error(result.error || "모델을 불러올 수 없습니다.");
        active = params;
        frames = result.frames.map(data => "data:image/png;base64," + data);
        get("faceA").src = frames[0];
        get("faceB").src = frames[10];
        get("captionA").textContent = params.a;
        get("captionB").textContent = params.b;
        get("strip").replaceChildren(...frames.map((src, index) => {
            const button = document.createElement("button");
            button.type = "button";
            button.setAttribute("aria-label", "얼굴 B " + index * 10 + "% 선택");
            const img = document.createElement("img");
            img.src = src;
            img.alt = "";
            button.append(img);
            button.addEventListener("click", () => { step.value = index; updateStep(); });
            return button;
        }));
        updateStep();
        get("status").textContent = params.epoch + " 에폭 · 11장 생성 완료";
    } catch (error) {
        if (request === revision) get("status").textContent = "생성 오류 · " + error.message;
    }
}

settings.addEventListener("submit", event => { event.preventDefault(); generate(); });
get("epoch").addEventListener("change", generate);
get("shuffle").addEventListener("click", () => {
    const values = crypto.getRandomValues(new Uint32Array(2));
    get("seedA").value = values[0] >>> 1;
    get("seedB").value = values[1] >>> 1;
    generate();
});
for (const [id, kind] of [["savePng", "PNG"], ["saveGif", "GIF"]]) {
    get(id).addEventListener("click", () => {
        if (active) get("status").textContent = kind + " 다운로드 요청 · " + active.epoch + " 에폭";
    });
}
step.addEventListener("input", updateStep);
generate();
