const probeInput = document.getElementById("probeInput");
const dropLabel = document.getElementById("dropLabel");
const dropText = document.getElementById("dropText");
const previewImg = document.getElementById("previewImg");
const searchBtn = document.getElementById("searchBtn");
const statusMsg = document.getElementById("statusMsg");
const resultsSection = document.getElementById("resultsSection");
const candidateGrid = document.getElementById("candidateGrid");
const reasoningBox = document.getElementById("reasoningBox");

probeInput.addEventListener("change", () => {
  const file = probeInput.files[0];
  if (!file) return;
  const url = URL.createObjectURL(file);
  previewImg.src = url;
  previewImg.style.display = "block";
  dropText.style.display = "none";
});

searchBtn.addEventListener("click", async () => {
  const file = probeInput.files[0];
  if (!file) {
    statusMsg.textContent = "Choose a probe image first.";
    return;
  }

  const region = document.getElementById("regionSelect").value;
  const topK = document.getElementById("topKInput").value;

  searchBtn.disabled = true;
  statusMsg.textContent = "Searching the region-specific index and asking the LLM to re-rank...";
  resultsSection.style.display = "none";

  const formData = new FormData();
  formData.append("probe", file);
  formData.append("region", region);
  formData.append("top_k", topK);

  try {
    const res = await fetch("/api/search", { method: "POST", body: formData });
    if (!res.ok) throw new Error(await res.text());
    const data = await res.json();
    renderResults(data);
    statusMsg.textContent = `Searched the "${data.region_used}" index only · probe read as: ${data.probe_title}`;
  } catch (err) {
    statusMsg.textContent = "Error: " + err.message;
  } finally {
    searchBtn.disabled = false;
  }
});

function renderResults(data) {
  candidateGrid.innerHTML = "";
  data.candidates.forEach((c) => {
    const card = document.createElement("div");
    card.className = "card";
    card.innerHTML = `
      <img src="${c.image_url}" alt="candidate ${c.pid}" />
      <div class="meta">
        <div class="pid">ID ${c.pid}</div>
        <div class="score">similarity ${c.score.toFixed(3)}</div>
        <div class="title">${c.title}</div>
      </div>
    `;
    candidateGrid.appendChild(card);
  });
  reasoningBox.textContent = data.llm_reasoning;
  resultsSection.style.display = "block";
}
