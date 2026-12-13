# TraceGate artwork

The mint path through the gate represents the evidence TraceGate selects for a repair.

<p>
  <img src="gate-ivory.png" width="192" alt="Navy gate, apricot sun and mint path on ivory">
  <img src="gate-navy.png" width="192" alt="Ivory gate, apricot sun and mint path on navy">
</p>

## Choose a file

Use the SVGs for print and layouts that change size. The PNGs are 1024 × 1024 pixels.

| Transparent icon | Vector | PNG |
| --- | --- | --- |
| Navy gate for light backgrounds | [SVG](gate.svg) | [PNG](gate.png) |
| Ivory gate for dark backgrounds | [SVG](gate-reversed.svg) | [PNG](gate-reversed.png) |
| One color for monochrome printing | [SVG](gate-monochrome.svg) | [PNG](gate-monochrome.png) |

For a profile picture, choose the [ivory](gate-ivory.png) or [navy](gate-navy.png)
square. Both leave room for a circular crop.

The [TraceGate wordmark](../docs/assets/tracegate.svg) follows the viewer’s
color scheme. The [compact icon](../docs/assets/gate.svg) uses wider gaps between
the pillars and steps for browser tabs and documentation headers.

<details>
<summary>Regenerate the PNGs</summary>

Run these commands from the repository root with `rsvg-convert` from librsvg.

```sh
for icon in gate gate-reversed gate-monochrome
do
  rsvg-convert -w 1024 "logo/$icon.svg" -o "logo/$icon.png"
done
rsvg-convert -w 832 --page-width 1024 --page-height 1024 --left 96 --top 96 \
  -b '#fff4e4' logo/gate.svg -o logo/gate-ivory.png
rsvg-convert -w 832 --page-width 1024 --page-height 1024 --left 96 --top 96 \
  -b '#103b4d' logo/gate-reversed.svg -o logo/gate-navy.png
```

</details>
