// Replaces the "Loading...." placeholder of embedded Highcharts figures with
// an explanatory message when the external Highcharts or jQuery scripts could
// not be loaded, e.g. when the documentation is viewed without internet access.
// Does nothing when the charts load normally.
window.addEventListener("load", function () {
  if (window.Highcharts && window.jQuery) {
    return;
  }
  var message =
    "Highcharts requires an internet connection. " +
    "Please use the Plotly or Matplotlib tab for offline viewing.";
  document.querySelectorAll("script:not([src])").forEach(function (script) {
    var code = script.textContent;
    if (code.indexOf("Highcharts.Chart(") === -1) {
      return;
    }
    var match = /"renderTo":\s*"([^"]+)"/.exec(code);
    var container = match && document.getElementById(match[1]);
    if (container && !container.querySelector(".highcharts-container")) {
      container.textContent = message;
      container.style.height = "auto";
    }
  });
});
