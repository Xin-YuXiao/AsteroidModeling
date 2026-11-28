// PCGS project page: copy controls, no tracking or dependencies.
document.querySelectorAll(".copy-btn").forEach(function (button) {
  button.setAttribute("aria-live", "polite");
  button.addEventListener("click", async function () {
    const element = document.getElementById(button.getAttribute("data-copy-target"));
    if (!element) return;
    let copied = false;
    try {
      if (navigator.clipboard && window.isSecureContext) {
        await navigator.clipboard.writeText(element.textContent);
        copied = true;
      } else {
        copied = copyFallback(element.textContent);
      }
    } catch (error) {
      copied = copyFallback(element.textContent);
    }
    button.textContent = copied ? "Copied" : "Select text to copy";
    button.classList.toggle("done", copied);
    window.clearTimeout(button.copyTimer);
    button.copyTimer = window.setTimeout(function () {
      button.textContent = "Copy";
      button.classList.remove("done");
    }, 2200);
  });
});

function copyFallback(text) {
  const previousFocus = document.activeElement;
  const textarea = document.createElement("textarea");
  textarea.value = text;
  textarea.setAttribute("readonly", "");
  textarea.style.position = "fixed";
  textarea.style.opacity = "0";
  document.body.appendChild(textarea);
  textarea.select();
  let copied = false;
  try {
    copied = document.execCommand("copy");
  } catch (error) {
    copied = false;
  } finally {
    textarea.remove();
    if (previousFocus && previousFocus.focus) previousFocus.focus();
  }
  return copied;
}
