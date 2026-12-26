# Poetic Cinema Director Guide (Aesthetic 3D-Orbit Filmmaking)

While many AI video guides focus on high-octane 2D anime combat, `orbit-mannequin` shines brightest in **poetic, atmospheric, live-action-inspired cinema**: graceful physical arcs, painterly color restraint, sculptural 3D architectural parallax, and unhurried emotional pacing.

Use this guide when writing prompts or assembling multi-shot shorts around an `orbit-mannequin` 3D graybox.

---

## 1. The Poetic Aesthetic Baseline (Avoid "Muddy Hyper-Realism")

Hyper-detailed photorealism prompts often push video models toward harsh pore noise, muddy skin shadows, and cluttered backgrounds. For elevated poetic beauty:

- **Idealized, luminous portraiture**: Specify clean, translucent skin lighting, refined facial elegance, and soft overcast or diffused winter daylight instead of gritty overhead sun.
- **Controlled 3-color palette + negative space (`留白`)**: Lock each world to a strict triad (for example: Song Dynasty snow courtyard = ink-charcoal slate + celadon/ivory silk + muted cinnabar plum blossoms; Nordic rain terrace = wet basalt gray + pale mist silver + soft warm amber lantern rim).
- **Painterly depth over micro-noise**: Let mist, falling snow, or fine drizzle separate foreground, performer, and background architecture—especially when your 3D camera sweeps `0° -> +145°` to reveal deep courtyard or skyline parallax.

---

## 2. The 4-Beat Secondary Physics Rule (Silk, Snow, Hair & Blades)

Static clothing and instant weightless motion kill cinematic immersion. Instead of writing generic intensifiers (*"make it epic / cinematic"*), choreograph every graceful movement across four physical beats:

1. **Lead (Core Initiation)**: The shoulder, waist, or wrist drives the arc first (`orbit-mannequin` locks this in 3D space).
2. **Lag (4–8 Frame Follow-Through)**: Long silk sleeves, ribbon sashes, coat hems, and loose hair ends trail slightly behind the pivot and keep drifting *after* the torso settles.
3. **Zero-Flash Clarity**: Explicitly forbid cheap white impact flashes, heavy bloom, or smoky blur over the focal point so the sword tip, sleeve fold, and expression remain razor-sharp.
4. **Delayed Environmental Echo**: Ground snow swirls upward *after* the heel pivots, plum petals lift in the blade's slipstream, or rainwater ripples outward a beat after the foot lands.

### Copy-Paste Aesthetic Physics Block
```text
[Poetic Motion & Secondary Physics]
Keep the performer's face, posture, and right-hand straight sword razor-clear throughout the slow 145-degree 3D camera orbit. No white impact flashes, no heavy motion blur, no lens flare obscuring the blade or face. Wide silk sleeves, waist ribbons, and hair strands lag naturally behind each turn and continue drifting softly after the body settles into the final lunge. Light snowflakes and a few crimson plum petals swirl upward in the wake of the blade a beat after each sweep.
```

---

## 3. Turning One 7-Second 3D Orbit Into a 19-Second Cinema Short

A single 7-second `orbit-mannequin` render is a strong tech demo; wrapping it with **bookend atmospheric shots** turns it into a festival-grade short film (proven in our `18.88s` *Snow Courtyard* hybrid master):

| Act | Duration | Framing & Role | Seam / Technical Spec |
| :--- | :---: | :--- | :--- |
| **Act 1 · Intro** | `~6.8s` (`165f`) | 2-shot atmospheric build: macro still life (pine branch / plum blossom / sword hilt) -> 3/4 side-profile gaze lift | Center-crop to `16:9`, Lanczos `1920x1080`, crisp **hard cut** directly into Act 2's opening beat |
| **Act 2 · Climax** | `~7.0s` (`169f`) | `orbit-mannequin` `0° -> +145°` 3D orbit hero shot (Seedance 2.5/2.6 `480p` + `RelayVSR x2` `1708x960` -> `1080p`, or MiniMax H3) | Subtle `eq` contrast/luma match to Act 1; locks the entire physical choreography & architectural parallax |
| **Act 3 · Outro** | `~5.2s` (`124f`) | Rear-side closing tableau generated from the final climax hold frame (blade lowered, snow settling, camera breathing gently) | Join with a **6-frame (`0.25s`) `xfade=fade`** over the pixel-matched lunge hold |

### Mandatory FFmpeg Finishing Guardrails
- **Fix `concat` -> `xfade` timebase mismatch**: FFmpeg `concat` resets output timebase to `1/1000000`, which crashes `xfade` unless you normalize both streams with `fps=24,settb=1/24` immediately before `xfade`.
- **Use `2.00:1` Univisium scope bars (`60px` top/bottom on `1080p`) instead of `2.35:1`**: Standard `2.35:1` letterbox crops 12.2% top/bottom and frequently slices off raised sword tips or overhead silhouettes; `2.00:1` delivers true widescreen framing while keeping full vertical choreography intact.
- **Broadcast audio loudness**: Normalize mixed foley/ambience/score to **`-16 to -17 LUFS`** (`EBU R128`, true peak `<= -1.0 dBFS`, `48kHz stereo AAC 192k`) with a soft limiter on intro transients.

---

## 4. Proven World Templates (Same `$0` Orbit Plate, Two Worlds)

- **World A — Song Dynasty Ink-Painting Snow Courtyard**:
  *Quiet Song Dynasty timber courtyard after fresh snowfall, soft celadon-white silk hanfu with muted indigo trim, pale idealized classical East Asian beauty, dark weathered pine branches with sparse crimson winter plum blossoms, diffused overcast silver daylight, tranquil ink-wash composition with generous negative space.*
- **World B — Poetic Nordic Rain Sky-Terrace**:
  *Minimalist misty Nordic slate terrace overlooking pale fjord clouds in fine silver drizzle, tall fair-skinned Nordic woman in a flowing charcoal wool-and-silk trench coat, ethereal diffused skylight with subtle warm amber lantern rim glow, serene melancholic Scandinavian cinema aesthetic.*
