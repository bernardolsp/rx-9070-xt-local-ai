async function load() {
  const res = await fetch("/api/incidents");
  const data = await res.json();
  const list = document.getElementById("list");
  list.innerHTML = "";
  for (const inc of data.incidents) {
    const li = document.createElement("li");
    li.textContent = `[${inc.severity}] (${inc.status}) ${inc.title} - ${inc.service}`;
    list.appendChild(li);
  }
}

document.getElementById("new-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const title = document.getElementById("title").value;
  const severity = document.getElementById("severity").value;
  const service = document.getElementById("service").value;
  await fetch("/api/incidents", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ title, severity, service }),
  });
  document.getElementById("title").value = "";
  await load();
});

load();
