fetch("/api/presets")
  .then((r) => r.json())
  .then((d) => {
    const ul = document.getElementById("presets");
    for (const p of d.presets) {
      const li = document.createElement("li");
      li.textContent = p.name;
      ul.appendChild(li);
    }
  });
