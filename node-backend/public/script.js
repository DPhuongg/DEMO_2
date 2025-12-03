// Gọi API
document.getElementById("btn-check").addEventListener("click", async () => {
    const text = document.getElementById("inputText").value.trim();

    if (!text) return alert("Vui lòng nhập văn bản!");

    const res = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text })
    });

    const data = await res.json();
    updateUI(data);
});


// RESET
document.getElementById("btn-reset").addEventListener("click", () => {
    document.getElementById("inputText").value = "";
    location.reload();
});


// Cập nhật UI
function updateUI(data) {

    // FINAL LABEL
    const label = document.getElementById("final-label");
    label.innerText = data.final_label;

    label.className = "text-2xl font-bold";

    if (data.final_label === "REAL") label.classList.add("text-green-600");
    else if (data.final_label === "FAKE") label.classList.add("text-red-600");
    else label.classList.add("text-yellow-600");

    document.getElementById("final-confidence").innerText =
        `(Confidence: ${data.final_confidence.toFixed(2)})`;


    // MODEL BAR UPDATE
    function formatPercent(x) {
        const p = x * 100;
        if (p >= 99.95) return "99.9"; 
        if (p < 0.1) return "0.1";
        return p.toFixed(1);
    }   
    function updateModel(name, prob) {

        const real = formatPercent(prob[0]);
        const fake = formatPercent(prob[1]);

        document.getElementById(`${name}-real-label`).innerText = `REAL (${real}%)`;
        document.getElementById(`${name}-fake-label`).innerText = `FAKE (${fake}%)`;

        document.getElementById(`${name}-real-bar`).style.width = `${real}%`;
        document.getElementById(`${name}-fake-bar`).style.width = `${fake}%`;
    }

    updateModel("A", data.models_used[0].prob);
    updateModel("B", data.models_used[1].prob);

    // SOFT VOTING 
    document.getElementById("sv-real").innerText = data.final_prob[0].toFixed(2);
    document.getElementById("sv-fake").innerText = data.final_prob[1].toFixed(2);

    // EXP
    document.getElementById("explain").innerText = data.explain;
}
