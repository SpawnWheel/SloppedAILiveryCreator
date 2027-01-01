# AMS2 AI Livery Studio

A desktop application in Python (PySide6) that automates the creation and installation of custom racing liveries for **Automobilista 2 (AMS2)** using Google Gemini multimodal AI (Nano Banana 2.1 by default, with Gemini Pro Image as a fallback).

---

## 🌟 Key Features

1. **Wireframe & Template Ingestion**:
   - Accepts `.png`, `.jpg`, `.psd`, and `.zip` archives via drag-and-drop.
   - Direct URL fetching with offline local caching.
   - Auto-extracts the primary UV wireframe from ZIP templates.

2. **Multi-Reference Board & Prompt Studio**:
   - Add 1–5 visual reference images with custom role tagging:
     - *Color Palette / Theme*
     - *Graphic Pattern / Accents*
     - *Sponsor / Decal*
   - Text prompt input for numbers, driver names, and livery themes.

   - **Paint finish** (under the prompt): *Auto* reads it from your prompt ("a chrome livery with ..."), or pick
     Gloss / Metallic / Chrome / Matte. With Metallic, Chrome or Matte the AI returns **two layers** in one request:
     the paint (gets the finish) and the stickers on top (logos, names, numbers - always normal gloss). They open in
     the Paint Editor with **every logo on its own layer** (`V` to drag, scale or turn it), the matching Base Livery is picked, and refinements keep the layers. Parts you call
     "not chrome" in the prompt go on the sticker layer. Needs Nano Banana 3; costs one extra picture per request.

   - **Session cost** (menu bar, top right): about how much the AI requests cost since you opened the app. Hover for each
     request. An estimate from Google's list prices - your Google bill is the exact figure.

3. **Interactive Markup Canvas & Drawing Tools**:
   - Draw visual notes, arrows, boxes, and text callouts directly onto the livery texture.
   - Color presets, custom palette picker, and adjustable brush sizes.
   - Non-destructive transparent overlay with full Undo and Clear.

4. **Multi-Turn AI Refinement Loop**:
   - Send annotated drawings and feedback notes back to Gemini multimodal AI.
   - Iterative version tracking (`v1`, `v2`, `v3`...) with `< Prev` and `Next >` navigation.
   - Want a different take? Just press **⚡ Generate Livery** again — every run is a new design (earlier ones stay in the version history).
   - **✅ Commit Livery** to lock in the approved revision before installation.

5. **Edit Already Created Liveries**:
   - Load existing custom liveries directly from AMS2 `Overrides/` car configurations.
   - Or open raw `.dds`, `.png`, `.jpg`, `.tga` files from anywhere on disk.
   - Or start from one of the game's own liveries: the **Stock AMS2 livery** tab reads them from your AMS2 install.
   - Annotate, iterate with AI refinement, and commit changes back into the game.

6. **In-Game Menu Preview (2048×768, transparent)**:
   - **✨ From Screenshot…** — load a screenshot of the finished livery in AMS2. Gemini finds the car, its outline and
     tyre contact points; the app cuts it out (keeping the car exactly as framed), places it on a transparent **2048×768** canvas and lets you
     fine-tune rotation / size / position / mirror / edge softness. Save it as a PNG and/or use it as the preview.
     No API key? Drag a box around the car on the screenshot and it is cut out locally (OpenCV GrabCut; dark ground
     shadow under the body may stay). `pip install rembg` adds an optional local matting model.
   - **One step with a reference**: choose a reference preview for the car once (remembered per car). From then on, opening
     a screenshot draws the finished preview straight away in the reference's pose, background removed (one AI request).
     **✂ Cut out instead** uses the game's own picture; a box around the car is optional for that.
   - **Upload…** uses an image as-is (centre-cropped to 8:3, never stretched).
   - Seamless 1-click fallback to the auto-generated flatpack crop.
   - Why 2048×768 and not the 2048×600 the `_dist.xml` mentions: the game shows previews in an ~8:3 frame, so
     2048×600 images look squashed from the sides. Published skin packs that look right use 2048×760/768 DXT5.

7. **Image Processing & Alpha Reflectivity Injector**:
   - Writes the **Gloss** level into the BODY alpha channel (AMS2's "paint fx" mask):
     - **Gloss**: Alpha 255 (full effect of the base paint) — default
     - **Semi-Gloss**: Alpha 210
     - **Satin**: Alpha 170
     - **Matte**: Alpha 80
   - **Gloss vs Base Livery:** the Base Livery (section 4) picks the paint *shader* — normal, Matte, Chrome,
     Metallic… whatever the car offers — plus every texture you don't replace. Gloss only controls how strongly
     that base paint's shine shows. For chrome/metallic, choose that base livery and leave Gloss on *Gloss*.
   - Gloss is never sent to the AI: the AI paints flat, unlit colour and the game supplies all lighting.
   - Resizes textures to 4096×4096px (4K).
   - Generates 2048×768px AMS2 UI menu preview images (transparency kept).

8. **DDS Conversion via Microsoft DirectXTex**:
   - Automatically downloads and bundles `texconv.exe`.
   - Converts textures to **BC3/DXT5** with full mipmaps (`-m 0`).
   - Converts wheel rims to **BC1/DXT1**, previews and rim blur textures to **BC3/DXT5** (alpha).
   - Decompresses and imports existing DDS liveries into full-fidelity RGBA images.

9. **Safe, Non-Destructive AMS2 Installation & Backup**:
   - Auto-discovers `%USERPROFILE%/Documents/Automobilista 2/Vehicles/Textures/CustomLiveries/Overrides/`.
   - Creates timestamped backups (`<car>_backup_YYYYMMDD_HHMMSS.xml.bak`) before modifying files.
   - Real-time **Livery ID Collision Warning** badge.
   - Surgical XML merging without disturbing existing slots or comments.
   - One-click rollback dialog to restore previous XML backups.
   - **Standalone ZIP Export** for sharing on modding hubs (Overtake.gg).

10. **Direct Pre-Made Livery Installation (No AI Needed)**:
   - Install pre-made `.dds`, `.png`, `.jpg`, `.tga`, or `.bmp` liveries sent by friends or downloaded from mod sites.
   - Preserves original Alpha channel reflectivity on DDS textures; applies chosen finish to PNG/JPG.
   - Optional custom menu preview thumbnail picker with auto flatpack fallback.
   - Automatically handles 4K resizing, mipmap generation, target folder creation, and XML override updates.

11. **🛞 Wheels / Rims** (new in 1.1):
   - Reads each car's `<car>_dist.xml` to list its real **Base Liveries** (e.g. `Default`, `Matte`, `Chrome`, or
     paint names like `ViperWhite`) and which textures it lets you override.
   - Load the rim texture from the car's template pack (PSD, DDS or PNG), then **✨ Paint rim with AI** (whole rim,
     or just accents on a transparent layer over your own colour) or pick a **Rim colour** - exactly that colour, pure
     white included, with the rim's own grooves and bolts. Every AI design is kept (◀ ▶).
   - **Tyre sidewall** (`TIREDIFF`, `tire_diff.dds`, 1024² DXT1 - 292 of 307 cars): load the tyre texture (e.g.
     `COMMON_TIRE_DIFF.psd`), select its card and the AI adds lettering / compound bands on a transparent layer
     (Nano Banana 3); the rubber stays as it is.
   - Rim AI requests use minimal thinking (config `ai_rim_thinking_level`, default `MINIMAL`).
   - The **spinning rim is made from the rim without AI** (turned 5-60° around its centre). Loading the car's own
     blur texture too is optional: its see-through pattern and blur strength are then used.
   - See-through spoke holes are kept: a rim with them installs as DXT5 like Reiza's own, not as solid DXT1.
     Installed as `WHEELDIFF` / `WHEELBLURDIFF` next to `body.dds`.

12. **🖌 Paint Editor tab** — a Photoshop / GIMP-style workspace for finishing AI results by hand (or painting a
    livery from a blank canvas):
   - **Tabs across the top**: *AI Generation · Paint Editor · Wheels / Rims · Install & Export*. Your edits stay in the
     Paint tab while you switch around; the current version and an **Install** button are always in the top-right corner.
   - **Floating toolbox** over the canvas (drag the grip, double-click it for two columns), a context-sensitive
     **options bar** (size, hardness, opacity, fill settings…), and **dockable panels** — Colour, Template, Panels,
     Properties, Layers — that you can drag, tab together, float or close. *Window ▸ Reset Workspace* restores the layout.
   - **Select template panels** (`W`): click a panel, `Shift`+click to add, `Alt`+click to remove, or drag across
     several. The **Panels** dock lists every panel with tick boxes (double-click to rename, e.g. "Left door").
     From then on the **brush, eraser, shapes, gradient, bucket, Fill and moving pixels all stay inside the selected
     panels**.
   - **PNGs / text placed while panels are selected are clipped to them** — you can still move, scale, rotate and flip
     them, but they never show outside those panels (*Layer ▸ Release Clip* frees them, *Clip to Selection* re-clips).
   - **Take a logo out of a sticker layer**: box (`M`) or lasso (`L`) round it, press `V` and drag - it becomes its own
     sticker (Alt+drag = a copy).
   - Marquee (rectangle / ellipse) and lasso selections, *Select ▸ Grow / Shrink / Feather / Inverse*, marching ants,
     a dimmed veil outside the selection, copy / paste / **paste in place**, **Layer via Copy** (`Ctrl+J`).
   - Soft brushes (hardness), gradients (to background colour or to transparent), template-aware bucket fill,
     recent colours + hex entry, layer drag-to-reorder, right-click canvas menu.
   - Your template is shown over the paint (opacity + blend mode). Never exported.
   - **✨ AI Edit** (`Ctrl+Shift+A`) — select one or more areas, describe what you want, and choose what the AI makes:
     - **🖌 Edit paint** repaints the selected areas (a new paint layer, with the car's own finish).
     - **🏷 Stickers** makes logos, numbers or names with a transparent background (Nano Banana 3). Each sticker is
       its own layer in *STICKERS & DECALS* that you can move anywhere, so only the logo itself gets the glossy
       sticker finish in game - the matte / metallic / chrome paint around it keeps its own.
   - **Chrome from an AI livery**: ask the AI for *white where the chrome goes*, then *Livery ▸ Make Colour Chrome…*
     turns the white into a Chrome layer (pick a tint for gold / yellowed chrome). **Weathered chrome** (ticked by
     itself when the livery has pale scuffs) turns those scuffs into darker, tarnished chrome instead of white paint
     flakes; rust and dirt stay as paint.
   - **Apply as New Version** adds `vN (Hand-painted)` and keeps you in the editor; re-opening that version restores all
     layers. Installing / exporting with unapplied edits asks whether to apply them first.
   - **Save your work** with *File ▸ Save Project* (`Ctrl+S`) or *Save Project As* (`Ctrl+Shift+S`), and open it again
     with *File ▸ Open Project* (`Ctrl+O`). A project is one `.ams2paint` file with every layer, panel clip and panel
     name. To install an opened project, click **Apply as New Version** first.

13. **📋 Copy for Other AI** — use ChatGPT, Gemini web or any other image AI instead of the built-in Gemini call:
   - The button next to **⚡ Generate Livery** (or *File > Copy Prompt + Images for Other AI*, `Ctrl+Shift+C`) writes a
     folder to `Documents/AMS2 Livery Studio/Prompt Packs/<team>_<date>/` with `prompt.txt` (system rules + your brief +
     geometry-lock and flat-colour rules in one pasteable prompt), `01_template.png` (flattened/padded exactly as the
     app sends it) and `02_…png` reference images in the order the prompt names them.
   - Prompt **and** images go to the clipboard — press `Ctrl+V` in the AI site's message box (Chrome/Edge). If a site
     only takes one kind, use **Copy Images** / **Copy Prompt** in the dialog, drag the thumbnails into the browser, or
     right-click a thumbnail > *Copy this image*.
   - **📥 Import AI Result…** loads the downloaded image as a new version (`vN (Other AI)`), removes the padding and
     auto-aligns it to the template. Change the folder with the `prompt_pack_dir` config key.

14. **📝 Template Notes tab** — tell the app about a car's template once, and every livery for that car benefits:
   - **Seams**: which panel edges meet on the real car (side panel ↔ bonnet, roof ↔ sides…). The app suggests them,
     you answer Yes / No. Stripes and colours then continue across panels: the AI is shown the seams, the app lines up
     the paint at each seam after generating, and the Paint Editor can carry paint and **wrap logos** across them.
   - **Zones**: boxes for the race number, licence plate, driver name, sponsor areas and keep-clear areas, with an
     arrow for "up on the car". The app stamps the number / plate / name itself, exactly in the box.
   - Saved per template — see [Template Notes: wrapping liveries around panels](#-template-notes-wrapping-liveries-around-panels).

15. **🪖 Helmet & Suit tab** — the driver's helmet, visor, race suit, gloves and seatbelts for the livery slot:
   - **Start from a texture for this car**: *📥 Use gear from an installed livery* (any skin pack you have in AMS2, same
     car listed first) or *📂 Load* a helmet / suit template or skin-pack file (PNG / PSD / DDS) on each card.
   - **Paint it yourself**: quick recolour (keeps stitching and shading) or **🖌 Paint by hand** in the Paint Editor.
   - **✨ Design with AI**: follows your description first and takes only the **colours** of your car's livery (not
     its stripes or shapes; untick *Use my car's colours* to ignore the car). Up to 3 reference pictures. One request
     per texture, with minimal thinking (config `ai_gear_thinking_level`; the livery keeps `ai_thinking_level`). The
     torso is designed first and the other parts follow it, so the set matches. Layout, transparency and size kept.
   - Installed with the livery by the normal **Install** button, or on its own with *Install helmet & suit only*.
     Opening an installed livery loads its helmet / suit too; unchanged ones are not rewritten.

---

## 🪖 How helmets & suits work in AMS2

Every car's `_dist.xml` documents two extra blocks, tied to a livery by the same `LIVERY` id:

```xml
<HELMET_OVERRIDE LIVERY="59" BASEHELMET="DEFAULT">
    <TEXTURE NAME="BODY" PATH="team\helmet.dds" />           <!-- shell, 2048², DXT1 -->
    <TEXTURE NAME="BODY_DIFF" PATH="team\helmet.dds" />
    <TEXTURE NAME="VISOR" PATH="team\helmet_visor.dds" />    <!-- visor, DXT5 -->
    <TEXTURE NAME="VISOR_DIFF" PATH="team\helmet_visor.dds" />
</HELMET_OVERRIDE>
<OUTFIT_OVERRIDE LIVERY="59" BASEOUTFIT="DEFAULT">
    <TEXTURE NAME="BODY_DIFF" PATH="team\suit_body.dds" />   <!-- torso; also ARMS_ / LEGS_ / GLOVES_ / SEATBELTS_DIFF -->
</OUTFIT_OVERRIDE>
```

Most cars' docs call the helmet textures `BODY` / `VISOR`, newer cars and published skin packs use `BODY_DIFF` /
`VISOR_DIFF`; the studio writes both names (same file). The helmet / suit layout depends on the car class's
driver model, so always start from a texture made for that car. Textures stay at their own aspect ratio
(power-of-two, max 2048). See `src/core/driver_gear.py`.


## 🛞 How wheels work in AMS2

A livery override only replaces the textures listed in the car XML. Anything not listed comes from the
`BASELIVERY` — that's why custom liveries normally keep the stock rims. Most cars' `_dist.xml` list:

| Texture name | What it is | Size / format |
|---|---|---|
| `WHEELDIFF` | rim colour (`rim_diff`) | 1024², DXT1 + mips (Reiza's own: DXT5, spoke holes in alpha) |
| `WHEELBLURDIFF` | rim when spinning fast (`rim_blur_diff`) | 1024², DXT5 + mips |
| `TIREDIFF` | tyre sidewall branding (`tire_diff`) | 1024², DXT1 + mips |
| `WHEELSPEC`, `WHEELBLURSPEC` | rim reflections (not edited by the studio) | 1024² |

So: either pick a **Base Livery** whose rims you like (section 4), or paint the rim in the **Wheels / Rims** tab
(`src/core/rims.py`); the blur texture is made from it. You need the rim texture from the car's template pack as the
starting point - for the Ginetta G40 that's `Wheel Rim/example-gin_g40_wheel_diff.dds` (or the PSD next to it), plus
optionally `example-gin_g40_wheel_blur_diff.dds` for the blur. The `spec` files aren't used.

## 🖌 Paint Editor shortcuts

**Tools:** `V` move · `W` panel select · `M` marquee · `L` lasso · `B` brush · `E` eraser · `Shift+G` gradient ·
`G` bucket · `N` line · `U` rectangle · `O` ellipse · `P` polygon · `T` text · `I` eyedropper · `H`/Space pan

**Selection:** `Shift` add · `Alt` subtract · `Ctrl+A` all · `Ctrl+Alt+A` all panels · `Ctrl+D` deselect ·
`Ctrl+Shift+D` reselect · `Ctrl+Shift+I` invert · `Ctrl+H` hide edges

**Edit:** `Ctrl+C` / `Ctrl+X` / `Ctrl+V` (pastes into the selected panels) · `Ctrl+Shift+V` paste in place ·
`Alt+Backspace` fill selection · `Del` clear selection · `Ctrl+J` layer via copy · `Ctrl+E` merge down ·
`Ctrl+Alt+G` clip layer to selection · `Ctrl+Z`/`Ctrl+Y` undo/redo · `Ctrl+Enter` apply as new version

**Brush & view:** `[` `]` size · `Shift+[` `Shift+]` hardness · `1`–`0` opacity · `X` swap colours · `D` black/white ·
wheel zoom · `Ctrl+0` fit · `Ctrl+1` 100% · arrows nudge a decal (Shift = 10px) · `Alt+1`…`Alt+5` switch tabs

---

## ✏️ Editing an installed livery (preview, rims, a quick decal)

1. **File → Open Existing Livery…** (or **📂 Load Livery to Edit…**) → *Installed in AMS2* → pick the car and slot.
   This fills in the car, slot, team, base livery, body, preview and rims for you.
2. Change only what you want:
   - **Preview only** — *✨ From Screenshot…* or *Upload…* (or drop an image) in the **In-Game Menu Preview** box.
   - **Rims** — recolour / AI / paint them in the **Wheels / Rims** tab, or ✕ one to go back to the base livery's rim.
   - **Add something to the livery** — **Paint Editor** tab → add your decal / text → **Apply as New Version**.
3. **Install to AMS2** with the same car + slot. The Install tab shows what will happen, e.g.
   *"Updating #51 in place - keeping body, rim as-is, rebuilding preview"*.

What the install does for a loaded livery:
- Files you didn't change are **not rebuilt** — the existing DDS is kept byte-for-byte (no recompression loss).
- Changed files are written into the livery's **own folder** (a new folder only if another slot shares it).
- When the body changes, its original **paint-fx mask (alpha)** is kept, so matte / chrome / gloss areas stay as they
  were. Pick a Gloss level after loading if you *want* to replace it with one flat level.
- Install to a different slot or car = a fresh copy; the original livery is left untouched.

### Starting from a stock AMS2 livery

**📂 Load Livery to Edit…** → *Stock AMS2 livery* → pick the car, click a picture, **Load**. It opens with its menu
picture, base livery (finish), rims / tyres and extras such as a windscreen banner, and goes to its own ID when that slot
is free, else to the car's first free one. Install makes it a normal custom livery.

- The game's files are only read, never changed (`src/core/stock_liveries.py`).
- About 1 in 10 use a special paint that custom liveries can't pick: the closest base is used and the tab says so. It
  also lists parts that can't come along (e.g. a rear-window sticker with no custom-livery name).
- Only cars whose paint is really in your game files are listed.
- Logos and numbers are part of one flat picture, not separate layers.

---

## 📝 Template Notes: wrapping liveries around panels

### Why liveries don't wrap on their own

A UV template is the car's body cut into flat pieces (*panels* or *islands*) and laid out on one sheet. The left side
and the bonnet are two separate pieces, often far apart, turned different ways and at slightly different scales.
On the car they touch; on the sheet nothing says so. So without help:

- the **AI** sees separate grey shapes and has no way to know that a stripe leaving the top of the side panel must
  come back in at the edge of the bonnet, and
- in the **Paint Editor** a stripe simply stops at the panel edge.

The **5 · Template Notes** tab is where you tell the app which edges meet (**seams**), and where the number, plate and
name go (**zones**). You do it **once per car**; it is saved with the template and used every time you generate or
paint for that car. Everything in the tab is optional — skip what you don't need.

### What you need

- The car's template loaded in the **AI Generation** tab (drag & drop the PSD / PNG / ZIP as usual).
- A template with clear panel outlines. If the app can't find separate panels, zones still work but tags and seams
  don't (the tab tells you).

Open the tab with **Alt+5**, the **5 · Template Notes** tab, or the *📝 Set up number, plate & seams for this
template ›* link under the template in the AI Generation tab.

### The screen

- **Left:** the template, redrawn as light-grey panels on a dark background (the same map the AI gets).
  Mouse wheel = zoom, **Ctrl+drag** or middle-drag = pan, double-click empty space = fit.
- **Right:** four steps, top to bottom.
- **Three modes** at the top right — **Select (S)**, **Zone (Z)**, **Link (L)**. The bar under the template always
  says what a click does in the current mode.

### Step 1 · Tag panels (about a minute)

Tags tell the app what each piece is, which makes the seam suggestions far better (a bonnet can meet a side; a
left side never meets a right side).

1. Make sure **Select (S)** is on.
2. Click a panel on the template — it turns blue.
3. Click the matching part on the little top-down car picture (**▲ front** is at the top; *Left side* is the car's
   left, i.e. the driver's side in a left-hand-drive car).
   Parts not on the picture: **Rear wing**, **Mirror**, **Other**. **Untag** removes the tag.
4. Repeat for the big panels: **Hood, Left side, Right side, Roof, Nose, Tail** (and Rear deck if the car has one).
   Several pieces can share a tag — e.g. a side split into door + fender: tag both *Left side*.
5. **One piece that covers several parts?** Some templates unwrap e.g. both sides *and* the roof as a single piece
   (the Ginetta G40 does: clicking one side selects the whole big shape). Select it once, then click **every** part
   it covers — *Left side*, *Roof*, *Right side*. Each click adds a tag (they show as *Roof + Left side + Right side*);
   clicking a part again removes it, **Untag** removes them all.

You don't have to tag vents, mirrors, slivers or small trim — leave them.

> **Joined pieces don't need seams between their parts.** Where the side and the roof are one piece on the sheet,
> paint already flows straight from one to the other — the AI is told so, too. Seams are only for places where the
> car is **cut apart** on the sheet: on the Ginetta that's the bonnet against the front of each side (the
> wings / fenders), and the bumpers against the sides. A seam can also join two edges of the *same* piece — where a
> wrap-around piece is cut open — link those by hand (click one edge, then the other).

> Tip: once any panel is tagged, **Suggest seams** only looks at tagged panels. That keeps the suggestions focused —
> tag every panel you want seams for.

### Step 2 · Seams (yes / no questions)

1. Press **✨ Suggest seams**. Pairs of edges the app thinks meet on the car light up in matching colours, dashed,
   numbered, with a **dot at the same end** of both edges. They also appear in the list with a confidence (e.g. `? 72%`).
2. The first suggestion is selected (drawn thicker, with a white halo). Look at both edges and answer:
   - **✔ Yes** — they meet on the car. The line turns solid and the next unanswered suggestion is selected.
   - **✖ No** — they don't. It's removed and won't be suggested again.
   - **Flip** — they meet, but the dots aren't at the same end of the two edges (e.g. front of the bonnet matched to
     the back of the side). Flip, then Yes.
3. **✔ All** says Yes to every suggestion still waiting — only use it once you've checked them.
4. Press **Suggest seams** again any time; it skips edges that are already linked and pairs you said No to.

**When a seam is missing or wrong — link it by hand:**

1. Switch to **Link (L)**.
2. **Click** right on the edge of the first panel to take the whole edge between two corners, **or drag along** the
   edge from where the seam starts to where it ends (for a seam that covers only part of a long edge, e.g. the part of
   the side panel's top edge that meets the bonnet). It turns white.
3. Click (or drag along) the matching edge on the other panel. The seam is saved straight away, already confirmed,
   with the direction worked out automatically. If the dots end up at opposite ends, select it and press **Flip**.
4. **Esc** cancels a half-made link.

To remove a seam: click it (Select mode) or pick it in the list, then **✖ No**, **🗑** or **Del**.

**What a good seam looks like:** the two edges are the same length on the car (roughly the same length on the sheet)
and the same shape mirrored — where one bulges out, the other curves in. Typical seams: side top edge ↔ bonnet edge,
side ↔ roof edge, nose ↔ bonnet front edge, side ↔ nose / tail corners.

### Step 3 · Zones (number, plate, name…)

1. Pick what goes there from the list: **Race number, Licence plate, Driver name, Sponsor area, Keep clear**.
   Picking switches to **Zone (Z)** mode.
2. **Drag a box** on the template where it goes.
3. Check the **arrow** in the box: it points to "up" on the car. Panels are often stored sideways or upside-down on the
   sheet, so a number on the left side may need the arrow pointing down or sideways. Select the zone and press
   **⟳** to turn it 90° at a time. (A new zone on a panel that already has a rotated placeholder or zone copies its
   direction.)
4. Optional: **Fixed text for this zone** — e.g. a different number on the roof, or a plate that always reads the same.
5. Draw one zone per place: race numbers usually go on both sides and the bonnet/roof — that's three zones.

Click a zone to select it; **🗑** or **Del** deletes it.

What the zones do:

| Zone | With *Stamp…after AI generation* on | With it off |
|---|---|---|
| Race number | AI leaves it plain, the app draws the number | AI is told where (and which way up) to paint it |
| Licence plate | the app draws a plate with your text | AI is told to paint a plate there |
| Driver name | the app draws the name | AI is told to paint it there |
| Sponsor area | AI is asked for a sponsor logo there | same |
| Keep clear | AI is asked for plain body colour only | same |

Race-number zones also replace the template's own placeholder digits, so the app's upright pass (re-painting
sideways / upside-down panels the right way up) uses your boxes too.

### Step 4 · Text and AI options

- **Race number** — leave empty to take it from your design brief (`#42`, `number 42`…).
- **Plate text** — e.g. `AMS 2`. Empty = plates aren't stamped.
- **Name** — leave empty to use the Driver Name from the Install & Export tab.
- **Font** — any installed font (default Arial Black). Numbers get a contrasting outline; the colour (white or black)
  is chosen from the paint underneath.
- **Stamp number / plate / name after AI generation** — see the table above.
- **Line up paint at seams after AI generation** — the seam fix described below.
- **Show confirmed seams to the AI (coloured marks)** — matching coloured dashes in the dark background next to both
  edges of each seam, plus a sentence in the prompt explaining them. The background is cut away after generation, so
  the dashes can never end up on the car.

All four steps save automatically (the top of the sidebar says *Saved: 4 tagged · 2 seams · 2 zones*).

### What happens when you press ⚡ Generate Livery

With notes saved for the loaded template:

1. The AI gets the template **with the seam marks** and a **TEMPLATE NOTES FROM THE USER** section in the prompt:
   - which panel is which car part (from your tags),
   - each zone's position on the sheet and which way is up, and what to do there — stamped zones and keep-clear
     zones are to be left *plain* (the panel's own paint colour, not the dark background),
   - every seam by colour, e.g. *"red: Left side (edge at x 22-58%, y 15%, dot at …) joins Hood / bonnet (…)"*, and
     the rule: paint each pair as if the two panels were one piece folded along that seam — a stripe that meets one
     edge 30% of the way from its dot enters the other edge 30% of the way from its dot.

   When the app stamps the numbers, the template's placeholder digits are left off the map and the map-reading rules
   say there are no numbers to paint. Custom prompts (*View / Edit Full Prompt*) still get the notes added.
   **Refine with AI** gets the same notes, except stamped zones read *"keep the number / plate / name that's there"*,
   so refinements don't paint over them.
2. The result is aligned and clipped to the template as before.
3. **Seam fix:** for each confirmed seam the app compares the paint just inside both edges. If a stripe or colour
   block reaches both edges but is a few pixels off, or a slightly different shade, it slides and blends a narrow band
   (≈2% of the sheet) on both sides so they meet. Where the paint on the two sides doesn't match at all (the AI didn't
   wrap that design), it **leaves it alone** — it never smears a design to fake a match.
4. **Stamping:** the number, plate and name are drawn into their zones.

The status bar reports what happened, e.g. *"2 seams lined up; seam 3: paint doesn't meet (left as is); text stamped"*.
The upright pass and Copy for Other AI use the notes too: Copy for Other AI gets the seam marks and zone text, and
results imported back get the seam fix (but aren't stamped).

### Wrapping by hand in the Paint Editor

**Livery → Seams (Template Notes)** has three commands. Each one puts its result on a **new layer**, so you can move,
erase, mask or delete it afterwards.

**Line Up Paint at Seams** — the same seam fix as above, on what you've painted so far. Run it after painting stripes
on both panels that almost meet.

**Continue Paint Across Seams…** — carries paint from one panel over onto the panel it meets:
1. Paint the stripe / colour on one panel (e.g. the left side), right up to the edge.
2. Press `W` and click that panel (Shift+click to add more panels) to select it.
3. Run the command and choose how far into the other panel (pixels; full strength for the first 60%, then fading).
4. For every linked edge of the selected panels, the colours at that edge continue straight into the partner panel.
   Then paint on from there, or erase what you don't want.

**Wrap Layer Across Seams** — logos and text across panels:
1. Place the logo (or text) where you want it on one panel, letting it **hang off the edge** at a linked seam — e.g.
   a sponsor that should start on the side and run up onto the bonnet. The overhang lands on the dark background
   on the sheet; that's expected.
2. Select the logo's layer and run the command.
3. The part hanging past the edge is folded onto the partner panel as if the sheet were bent along the seam: same
   position along the edge, same distance in (scaled if the two panels are unwrapped at different sizes). It appears
   as a new layer *"<logo> (wrapped)"* with the same opacity, blend and finish.
4. Hide the overhang on the sheet: select the logo's own panel (`W`, click it), select the logo layer, then
   **Layer → Clip Layer to Selection** (`Ctrl+Alt+G`).
5. Moved or resized the logo afterwards? Delete the *(wrapped)* layer and run the command again.

The fold follows the edge in a straight line, which is exact for most seams. On a strongly curved seam a large logo
can look slightly bent across it — keep the part that crosses a curved seam small.

### Where notes are saved

`Documents/AMS2 Livery Studio/Template Notes/<id>.json` — one small JSON file per template (the id comes from the
template image, so the same template file finds its notes again, whatever its file name). Change the folder with the
`template_notes_dir` config key. Copy a file to share a car's setup with a friend who uses the same template.

Config keys: `stamp_text_after_ai`, `seam_fix_after_ai`, `template_seam_marks` (all on by default), `stamp_number`,
`stamp_plate`, `stamp_name`, `stamp_font`, `stamp_plate_colour` (default `#f2f2f2`).

### Troubleshooting

- **"Couldn't find separate panels in this template"** — the template has no clear outlines (e.g. a photo-like
  template). Zones still work; seams need panels.
- **Suggestions are rubbish** — tag the big panels first, then suggest again. Messy templates with lots of small
  pieces will need some links by hand (Link mode).
- **The seam fix didn't change anything** — the status bar says *"paint doesn't meet"*: the AI didn't carry that design
  across. Generate again, or paint it across in the Paint Editor (Continue Paint / Wrap Layer).
- **Stripes now meet but in a V** — the dots were at opposite ends: select the seam, press **Flip**.
- **Number is upside-down / sideways** — select its zone and press **⟳** until the arrow points to the car's roof
  (side zones) or the car's front (bonnet / roof zones, depending on the car).
- **Nothing was stamped** — the number comes from *Race number* or the brief, plate text must be filled in, the name
  comes from *Name* or the Driver Name, and *Stamp…after AI generation* must be ticked.

---

## 🚀 Getting Started

### 1. Requirements & Installation

```bash
# Clone or navigate to the repository
cd AIDesigner

# Install dependencies
pip install -r requirements.txt
```

Dependencies:
- `PySide6`
- `pyqtdarktheme`
- `google-genai`
- `Pillow`
- `psd-tools`
- `requests`
- `defusedxml`
- `numpy`, `opencv-python-headless` (fast paint-bucket fill; the editor falls back to a slower fill without OpenCV)

### 2. Configure Google Gemini API Key

1. Obtain an API key from [Google AI Studio](https://aistudio.google.com/).
2. You can either:
   - Set the environment variable: `set GEMINI_API_KEY=AIzaSy...`
   - Or open the app, click **File -> Settings / API Key...**, and paste your key.


### AI model settings

- **Model:** `gemini-nano-banana-2.1` (Nano Banana 2.1). Older configs that still point at
  `gemini-3.1-flash-image` are moved to it automatically; the older models stay in the list as fallbacks.
- **Thinking:** `medium` on every livery / panel / refinement request (config key `ai_thinking_level`); rims and helmet / suit use `minimal` (`ai_rim_thinking_level`, `ai_gear_thinking_level`).
- **Google Search grounding:** Web Search **and** Image Search are switched on for image requests, so the model can
  look up real sponsor logos, team colours and reference photos (config key `ai_search_types`, e.g. `["web", "image"]`,
  `["image"]`, or `[]` to turn it off). Grounded requests are billed separately by Google after the free monthly allowance.
  Requires `google-genai >= 1.67` — run `pip install -U -r requirements.txt`.

### 3. Launch the Application

Double-click **`AMS2 Livery Studio.pyw`** to start the studio without a console window (Windows runs `.pyw`
files with `pythonw.exe`). What the console would have shown is written to
`%APPDATA%\AMS2 AI Livery Studio\logs\studio.log` (the previous run is kept as `studio.previous.log`), and an
unexpected error pops up a message box pointing at that file.

Desktop shortcut with the app icon (PowerShell):

```powershell
$s=(New-Object -ComObject WScript.Shell).CreateShortcut("$([Environment]::GetFolderPath('Desktop'))\AMS2 AI Livery Studio.lnk"); $s.TargetPath=(Get-Command pythonw).Source; $s.Arguments='"' + (Resolve-Path 'AMS2 Livery Studio.pyw') + '"'; $s.WorkingDirectory=(Get-Location).Path; $s.IconLocation=(Resolve-Path 'assets\app.ico').Path; $s.Save()
```
(run it from the project folder)

With a console (handy for debugging):

```bash
python main.py
```

---

## 🏎️ Workflow Guide

1. **AI Generation tab — Template or Existing Livery**:
   - Drag & drop a UV wireframe image or ZIP from your AMS2 template collection.
   - *Or* click **📂 Load Livery to Edit...** to pull an existing car livery from your AMS2 Overrides or an image/DDS file!
   - *Optional, once per car:* **Template Notes tab** — link the panel edges that meet (for designs that wrap from
     the sides onto the bonnet) and box where the number / plate / name go. See
     [Template Notes](#-template-notes-wrapping-liveries-around-panels).
2. **AI Generation tab — References & Prompt**:
   - Upload reference images and describe your theme, driver name, and numbers.
3. **AI Generation tab — Preview, Draw Annotations & Refine**:
   - Click **⚡ Generate Livery** to create the initial design.
   - Use the **Markup Tools** (Pen, Arrow, Box, Text Callout) to circle areas or point arrows directly on the texture.
   - Type feedback in **Refinement Notes** (e.g. *"Make stripes thinner, move decal to door as drawn"*).
   - Click **🔄 Refine with AI** to iterate as many times as you want across versions (`v1`, `v2`, `v3`...).
   - Press **⚡ Generate Livery** again any time for a completely new alternative.
   - Switch to the **🖌 Paint Editor** tab (or click **Edit in Paint Editor**) to select panels and paint inside
     them, add sponsor PNGs and numbers that stay within their panels, then **Apply as New Version**.
   - When satisfied, click **✅ Commit Livery**!
   - Optionally build the preview with **✨ From Screenshot…** (or *Upload…* an image) in the **In-Game Menu Preview**
     box, or leave it on Auto (flatpack). Typical loop: install → screenshot the car in game → From Screenshot →
     Install again (only the preview is rebuilt).
4. **Install & Export tab — AMS2 Target**:
   - Select the car folder (e.g. `bmw_m4_gt3`), Livery ID (e.g. `51`) and **Base Livery** (read from the car's `_dist.xml`).
   - Enter your Team Name and Driver Name.
5. **Install & Export tab — Deploy or Export** (or the **Install to AMS2** button in the top-right corner):
   - Click **💾 Install to AMS2 (Auto-Backup)** for instant in-game installation of your generated design.
   - Or click **📥 Quick Install Livery File...** to directly install a friend's `.dds`, `.png`, or `.jpg` livery file into the selected car slot without using AI.
   - Or click **📦 Export as Shareable ZIP** to package a drop-in mod archive (includes custom rims, and a README with
     the XML block to paste if the receiver already has their own `<car>.xml`).

---

## 🧪 Running Tests

```bash
python -m unittest discover -s tests -p "test_*.py" -v
```

---

## 📝 Changelog

### Unreleased
- **📝 Template Notes tab**: per-template panel tags, seams (suggested from edge shape / mesh vertices, confirmed with
  Yes / No, or linked by hand) and zones (number, plate, name, sponsor, keep clear). Seams are shown to the AI as
  coloured background marks and lined up after generation; number / plate / name are stamped into their zones. Paint
  Editor: *Livery → Seams* — Line Up Paint, Continue Paint Across Seams, Wrap Layer Across Seams (logos across
  panels). (`src/core/template_notes.py`, `src/core/seams.py`, `src/ui/template_notes_panel.py`,
  `src/ui/text_stamp.py`)
- **Preview from Screenshot**: AI-assisted cut-out, levelling and framing of an in-game screenshot into a transparent
  2048×768 preview PNG (`src/core/preview_builder.py`, `src/ui/preview_screenshot_dialog.py`).
- **Previews are now 2048×768 DXT5** (were 2048×600 DXT1): fixes previews looking squashed from the sides in game and
  keeps transparent backgrounds. Uploaded images are centre-cropped, never stretched.
- **Edit an installed livery in place**: after *Open Existing Livery*, Install only rebuilds what you changed (e.g. just
  the preview), keeps the untouched DDS files and the original body alpha mask, writes into the livery's own folder,
  and removes rims you cleared (previously a cleared rim stayed in the XML).
- **Tabbed, Photoshop-style layout**: AI Generation · Paint Editor · Wheels / Rims · Install & Export tabs; the Paint
  Editor is now a tab with a floating toolbox, options bar and dockable panels instead of a pop-up window.
- **Panel selection**: select one or more template panels and every paint tool stays inside them; pasted PNGs and text
  are clipped to the selected panels. Marquee / lasso, grow / shrink / feather / invert, copy / paste in place,
  layer via copy, soft brushes, gradient tool, recent colours, right-click menu, blank-canvas start.
- Fixed: re-opening a hand-painted version and cancelling no longer changes that version's stored layers.
- Fixed: group titles with "&" showed an underscore instead.
- **📋 Copy for Other AI**: export prompt + template + reference images to a folder and the clipboard, and import the
  other AI's result back as an aligned new version.

### 1.1.0
- **Wheels / Rims tab** with quick recolour, AI match and hand painting; installs `WHEELDIFF` / `WHEELBLURDIFF`.
- **Paint Editor** (layers, decals, text, template-aware bucket fill, project files).
- **Base Livery picker** populated from each car's `_dist.xml` (previously always `Default`, which some cars such as the
  Viper ACR don't have).
- **Preview image is now 2048×600** as documented by AMS2 (was 252×64).
- **Safer XML editing**: Reiza's own `_dist.xml` files are not always valid XML. The old writer then rebuilt the car XML from
  scratch and could silently drop your other liveries. Edits are now spliced into the original text — comments, other
  liveries and textures the studio doesn't manage are kept, and new car XMLs start as a copy of `_dist.xml` like AMS2 asks.
- AI: real 4K → 2K → default size fallback per request, stops immediately on an invalid API key, clearer error messages,
  preview model IDs added to the fallback list.
- Loading an installed livery also restores its rims and base livery, and no longer doubles the "#51" suffix in the team name.
- ZIP export README now points to the game install folder and includes the XML block to paste.
- Compact actions panel, warning before quitting during a running install/generation.
