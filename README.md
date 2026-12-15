# Alexandrov Puzzle

**[Open the interactive puzzle on GitHub Pages](https://shizuo-kaji.github.io/AlexandrovPuzzle/?lang=en)**

**English** · [日本語](README.ja.md)

How many shapes can you make from a single cross of six squares? In Alexandrov Puzzle, the same sheet can close into five different shapes. This browser app lets you design the sheet, watch it fold and make a copy from paper or 3D-printed panels. [Original paper, Bridges 2022](https://archive.bridgesmathart.org/2022/bridges2022-371.html)

<img src="images/image0.jpg" width="560" alt="The flat Latin-cross puzzle and its folded forms">

## How the puzzle works

The cross has fourteen unit edges around its boundary. Choose which edges to join in pairs and where to fold the paper. Alexandrov’s gluing theorem says that if the joined surface has the topology of a sphere and the angles meeting at every point sum to at most 360°, its intrinsic geometry determines a unique convex polyhedron up to congruence. This includes the flat case of a polygon covered on both sides. A joined edge can run across the middle of a face.

We enumerate whole-edge pairings by *zipping*. Each step joins the two boundary edges meeting at a chosen vertex. Repeating the operation closes the surface. The nine crease patterns below give the five possible shapes under these edge-to-edge gluings. The eight non-cube patterns each have a distinct mirror image, marked with a superscript *m* in the studio.

| Shape | Original patterns |
| --- | --- |
| Cube | C0 |
| Doubly covered quadrilateral | Q0, Q1 |
| Tetrahedron | T0, T1 |
| Pentahedron | P0, P1 |
| Octahedron | O0, O1 |

<details>
<summary>How the 14 boundary vertices are numbered</summary>

```text
      14───1
       │   │
  12──13   2───3
   │           │
  11──10   5───4
       │   │
       9   6
       │   │
       8───7
```

The crease definitions number the boundary vertices clockwise from the upper right corner. The letters A–G on a printed template identify the seven pairs of edges to join for that particular pattern. [Crease definitions](web/geometry/patterns.js)

</details>

## Design a sheet

Open **Find by shape**, check the shapes you want to fold and select **Search**. The studio tries one original or mirrored pattern per shape and finds the smallest square edge supported by your selected pin hinge, from 20 to 300 mm in 0.1 mm steps (5 mm steps for the sprung-cheek joint, 1 mm steps for cone hinges & snap seams). Ties favor fewer panels, then fewer hinges. Select **Use this design** to load the winning patterns and dimensions.

1. In **Pattern overlays**, select the patterns you want to build. Use the **Mirror** checkbox on each card to reflect that pattern independently. C0 is symmetric. **Find by shape** always considers both orientations of each distinct pattern. For C, T and Q it considers 1 × 4 × 4 combinations.
2. Switch **Assembly target** between the selected patterns and move the **Assembly** slider. Use **Edit creases** to try individual folds or display the seven pairs of matching seam letters A–G.
3. In **Fabrication dimensions**, the square edge defaults to the minimum that fits the selected hinges. For example, O1 + Q0 with the default print-in-place pin shows “≥ 39.8 mm”. Changing the pattern, creases or hinge settings recalculates the minimum. The search first tries sizes about 15% apart, upwards. As soon as one fits, you can use it while the search checks smaller sizes in 0.1 mm steps. If none fits, the field says so. You can also enter a custom size. Intersections between creases divide the sheet into panels. Select **Minimum angle**, **Smallest panel** or **Closest vertices** to locate the corresponding feature on the net. Workshop warnings appear below 15°, 25 mm² and 3.2 mm, respectively.
4. In the **3D view**, select an assembly kit and switch between **Print layout** and **Assembled**. Print layout matches the orientation in the 3MF. Assembled shows the printed parts folded into the selected **Assembly target**. The pin hinge, magnet and snap kits also have a **Fit sample** view.
5. Open **Advanced → Pin hinge style**. **Cone hinges & snap seams** is the studio default, opening on C0 + T1 + P1m + O0m at 66 mm on one 256 mm plate (supporting any non-Q combination, 1-plate or centered 2-plate layouts, 66 mm standard vs 75 mm large cones, and corner adhesion tabs). Choose **Double-cone hinge** or **Printed straight pin** to make a slim hinge that holds a fold by friction, **Sprung-cheek joint** for separate panels that snap together at every crease and seam, or **Print-in-place pin** for the original captive hinge and its four clearance settings. The sample, full kit and minimum-size search all use the selected style and dimensions.
6. **Share** copies a link with the crease selection, dimensions, print view and hinge settings. **Export** generates the fabrication files in your browser.

![Studio showing an octahedron and the shared crease pattern](images/studio-en.webp)

## Make the puzzle

**Export** makes a paper net, a folded model, or an assembly kit in one of eight ways. Choose the kit in the 3D view (**Pin hinges**, **Tape hinges**, **Magnetic bridges** or **Snap links**) and the kind of pin hinge under **Advanced → Pin hinge style**.

### The ways to make it

| Way | How it works | What you need | Strength and hold |
| --- | --- | --- | --- |
| Paper net (PDF) | Print on A4 or Letter at 100%, cut the outline, fold, and tape the perimeter edges. | Light cardstock, a ruler, a blunt scoring tool, scissors, removable tape | Light and endlessly refoldable. The creases weaken with repeated folding. |
| Folded model (STL or 3MF) | Print the finished shape in one piece, with shallow grooves on the creases and joined edges. | An FDM printer, PLA or PETG | The sturdiest: one solid piece. It does not refold. |
| Print-in-place pin | Print the flat cross with the pins already inside their hinges. | One rigid filament, removable tape for the perimeter | The pins cannot come out. The hinges turn freely and do not hold an angle. |
| Double-cone hinge | Press the cones at both ends of a hub, part of one panel, into two sockets on its neighbour. A tab and notch close one or two perimeter seams of each shape. | One filament | Friction holds the fold angle. The perimeter catches open when pulled. |
| Printed straight pin | Push a 1.75 mm pin, printed in the panel material, through alternating knuckles. | One filament, removable tape for the perimeter | Friction on the pin holds the fold angle. |
| Sprung-cheek joint | The same press-in joint at every crease and perimeter seam. The panels print separately. | One filament (tested in PLA) | Does not pull apart, and every perimeter edge is closed. To open one, push the cheek aside with a fingernail and lift. |
| Cone hinges & snap seams | Loose 45° print-in-place cone hinges across any non-Q net. Splits into two half-sheets (joined by 2 opposing flat-printed locking waist pins) or prints in one piece at smaller edges; built-in XY-spring snaps close every perimeter edge without loose pins. | PLA, a 256 mm plate | The cone hinges move straight off the plate from 0 to 135°. Twin opposing waist pins lock solidly across 6 barrels; perimeter snaps click shut and pull apart gently to refold. |
| Tape hinge | Print 1.2 mm panels flat, lay them on the template and bridge the gaps with thin tape. | PLA, thin flexible tape, the actual-size template | As strong as the tape. With repeated folding the tape peels or tears. |
| Magnetic bridge | Glue disc magnets into the panel pockets and join them with fabric bridges that carry a magnet at each end. | PLA, Ø4 × 1 mm disc magnets (48 for the 60 mm cube), two-part epoxy, thin woven fabric, needle and thread | Magnetism holds; peel a bridge from one end to open it. A hard pull or knock separates it. Keep magnets out of children's reach. |
| Snap link | Print the studded panels in rigid filament and the links in flexible TPU, and press the link holes over the studs. | PLA or PETG, TPU 95A | The TPU holds by its elasticity; lift a link one end at a time to open. |

### Print estimates

The table gives the figures for the cube C0 at a 60 mm square edge, sliced for a Bambu Lab P2S (0.4 mm nozzle) in PLA with 0.20 mm layers and no supports. Times are the slicer's estimates and leave out plate preparation and assembly. For **Cone hinges & snap seams**, the four-shape figure is for the default 66 mm C0 + T1 + P1m + O0m half-sheet kit (one 256 mm plate with 23 mm bed margins).

The smallest edge is the smallest size for which the app makes the kit. For the cube, every way except the sprung-cheek joint goes down to the app's lower limit of 20 mm. The four-shape figure is for C0 + T1 + P1m + O0m overlaid on one sheet.

| Way | Print time | Filament | Size on the bed | Smallest edge (cube / four shapes) |
| --- | --- | --- | --- | --- |
| Paper net | — | One A4 sheet (20 pages for four shapes at 75 mm) | 180 × 240 mm (the cross) | — |
| Folded model | 59 min | 61 g | 60 × 60 × 60 mm | — |
| Print-in-place pin | 41 min | 35 g | 203 × 203 × 5.1 mm | 20 mm / 81.9 mm |
| Double-cone hinge | 43 min | 27 g | 133 × 195 × 3.0 mm | 20 mm / 278.1 mm |
| Printed straight pin | 47 min | 30 g | 236 × 236 × 2.6 mm | 20 mm / 58.3 mm |
| Sprung-cheek joint | 1 h 39 min | 46 g | 172 × 204 × 4.2 mm | 40 mm / 110 mm |
| Cone hinges & snap seams | 2 h 39 min (sample 15 min) | 76 g (sample 6 g) | 220.4 × 205.4 × 4.2 mm (66 mm 4-shape) | 20 mm / 66 mm |
| Tape hinge | 31 min | 29 g | 208 × 208 × 1.2 mm | 20 mm / 33.5 mm |
| Magnetic bridge | 53 min | 40 g | 206 × 206 × 2.0 mm | 20 mm / 111.6 mm |
| Snap link | 44 min | 31 g (the 17 TPU links weigh under 1 g) | 255 × 255 × 3.2 mm | 20 mm / 96.4 mm |

With the double-cone hinge, the perimeter latches of these four shapes fit only from 278.1 mm to about 295 mm, where the sheet measures 834 × 1112 mm. At their smallest four-shape size, several sheets outgrow one 256 mm plate: the print-in-place sheet needs 277 mm square, the magnetic kit 386 mm, the snap kit 411 mm and the sprung-cheek kit about 356 mm. Except for the print-in-place pin, every kit exports its panels as separate objects, so you can spread them over several plates in the slicer.

Print results are on record for the print-in-place pin (photos below) and the sprung-cheek joint (PLA fit samples and a cube kit). Whatever the way, print the fit sample before the kit and check the fit and hold with your own material and settings.

### Paper net and folded model

Print on A4 or Letter at 100%. Large templates span several sheets. Check the scale bar, match the registration marks and tape the sheets together, then cut the outer boundary and fold along the dashed lines. A combined net includes an extra page for each target showing which creases to fold and which edges to join.

Print the assembled shape with shallow grooves marking creases and joined edges. The flat Q models are 2.4 mm thick so that the pattern is visible on both sides.

### Export and panel names

Under **Export → Assembly kit**, choose a joint and file format. The 3MF opens at actual size with all parts resting on the bed and rotated together to fit the smallest possible square footprint. The double-cone, sprung-cheek and cone-hinge/snap-seam kits open in the layout they packed themselves. The ZIP contains the STLs, full-size template and instructions in English and Japanese. The double-cone, sprung-cheek, cone-hinge/snap-seam, printed straight-pin, magnetic and snap kits also include placement diagrams. The sprung-cheek map also lists the folding order.

Each panel has a name: a three-letter code for the net, followed by its number, counting along the rows of the net from the top, left to right (QBP12, say). The same net gives the same names in every kit, and a different set of patterns or creases almost always gives a different code (two nets share one with odds of 1 in 13,824). Except for the print-in-place pin, the 3MF holds one object per panel under its name. The map uses the same panel names in print and assembly positions.

If some panels fail to print, **Reprint failed panels…** in the export dialog writes a 3MF of just those panels, placed away from where they failed. It is not offered for the print-in-place pin and the cone-hinge & snap-seam kits, whose panels print joined. Pin hinges, magnetic bridges and snap links each have a fit sample you can download separately as a ZIP or 3MF. Open **Build guide** for the assembly sequence.

From the command line, the scripts in `scripts/` write kits for the Bambu Lab P2S. Each writes a new folder and never into an existing one.

| Script | Writes |
| --- | --- |
| `node scripts/p2s-kit.mjs cone C0,T0,Q0,P0,O0 60` | The double-cone hinge kit (two plates, with panel maps) |
| `node scripts/p2s-kit.mjs snap C0,T0,Q0,P0,O0 80` | The snap-link kit (two PLA plates of panels and the TPU links) |
| `node scripts/sprung-shared-kit.mjs C0,P1m,O0 71.5 --plates=2` | The sprung-cheek kit; with a plate count, the panels sit 10 mm apart and at least 20 mm from the rim |
| `node scripts/p2s-halfsheet-kit.mjs` | The 66 mm cone-hinge & snap-seam half-sheet kit (use `--two-plate --standard` for 75 mm two-plate layout) |
| `node scripts/reprint.mjs <kit folder> UUA14 UUA15` | A 3MF of just the failed parts, placed away from their old places. Without names, it writes maps of the part names on each plate. |

### Double-cone hinge and printed straight pin

Each double-cone hinge has one solid hub with an outward-facing cone at each end. Both ends seat in the adjoining panel. At each marked perimeter seam, a projecting tab on one panel fits into a notch on the neighbouring edge. [Fit sample (3MF)](https://shizuo-kaji.github.io/AlexandrovPuzzle/models/hinge-snap-cone-single-latch-sample-double-cone.3mf) · [Fit sample with map and instructions (ZIP)](https://shizuo-kaji.github.io/AlexandrovPuzzle/models/hinge-snap-cone-single-latch-sample.zip) · [O1 + Q0, 34 mm (3MF)](https://shizuo-kaji.github.io/AlexandrovPuzzle/models/O1-Q0-hinge-snap-cone-single-latch-34mm.3mf) · [Kit with map (ZIP)](https://shizuo-kaji.github.io/AlexandrovPuzzle/models/O1-Q0-hinge-snap-cone-single-latch-34mm.zip)

For the straight-pin kit, print a straight 1.75 mm pin for each joint using the same material as the panels. Fit it through the alternating knuckles from either end. [Fit sample (3MF)](https://shizuo-kaji.github.io/AlexandrovPuzzle/models/hinge-filament-sample.3mf) · [O1 + Q0, 30 mm (3MF)](https://shizuo-kaji.github.io/AlexandrovPuzzle/models/O1-Q0-hinge-filament-30mm.3mf) · [Kit with map (ZIP)](https://shizuo-kaji.github.io/AlexandrovPuzzle/models/O1-Q0-hinge-filament-30mm.zip)

![Exploded fit samples. On the left, both ends of a single pivot seat in the neighboring panel. On the right, a separate 1.75 mm straight pin fits into alternating C-shaped knuckles. Below, a tab fits into an edge notch to hold the cube closed.](images/friction-hinges.webp)

Orange and green show the two mating panels. The pivot is one solid piece with an outward-facing cone at each end. Align the pivot between the two sockets and press near the joint. The sockets spread, then spring back over the ends of the pivot. The lower views show the perimeter fitting on the C0 cube. The use of cones and sockets for pivot retention was inspired by the Kaleidocycle hinge. [Kaleidocycle cone and socket design](https://github.com/shizuo-kaji/Kaleidocycle/blob/dd0a1f093665f68f363921f620de96c5979eca8d/python/src/kaleidocycle/cad.py#L1040-L1068)

The full width of the hub joins the 1.0 mm sheet. Its two cones rotate about a common axis in the sockets. Narrow rims bring the edges together along the folded seams.

A solid tab with a shallow recess fits into a notch in the adjoining panel. One wall of the notch can flex into a slit in the sheet. Its small bump runs up the side of the tab and settles into the recess when the edges meet. A guide on the opposite wall keeps the tab from slipping sideways. Opening the seam lifts the bump out of its recess. The 20 mm cube and the 34 mm two-shape kit each fasten at two sites per shape. The 60 mm five-shape kit uses one site per shape.

Connect the two tabs to the center panel of the three-panel sample to test hinge grip. Fold the free edges together to form a 90° seam, as on the cube. Press the tab into the notch and let go to check that it stays closed. The 20 mm C0 cube and the 34 mm O1 + Q0 double-cone hinge kit each fit on a single plate. [Cube (3MF)](https://shizuo-kaji.github.io/AlexandrovPuzzle/models/C0-hinge-snap-cone-single-latch-20mm.3mf) · [Cube with placement map and instructions (ZIP)](https://shizuo-kaji.github.io/AlexandrovPuzzle/models/C0-hinge-snap-cone-single-latch-20mm.zip)

Use the table in the ZIP placement diagram to find the seam and panel numbers for the chosen shape. A filled circle marks the tab and an open circle marks the notch. Fold the edges together. Hold both panels close to the catch and press the tab into the notch. To release it, hold the same edges and reverse the closing motion.

The straight-pin hinge uses C-shaped knuckles along the usable part of each edge. The longer fit-sample pin is 12.9 mm long. Print it on its flat face, 0.52 mm below its axis. Press the pin in from above where access from the end is blocked.

To set the grip, print the three-panel sample with your intended material and settings. On the double-cone hinge, check that both sockets stay engaged and their roots show no cracking or whitening after opening and closing. Hold the center and let go of each tab at 45° and 90°. If a fold binds, increase **Bore diameter offset** by one 0.05 mm step and print a fresh sample. If it drifts, check that both seats engage and use a smaller offset within the available range. The double-cone hinge defaults to −0.10 mm and accepts −0.15 to +0.15 mm. The straight pin defaults to −0.05 mm.

For the **60 mm five-shape double-cone hinge kit** (C0 + T0 + Q0 + P0 + O0), all 30 panels fit at full scale on one 256 × 256 mm bed. Open the single-plate 3MF at 100%, keep its supplied layout and print by layer. To print the sample in the same run, choose the 33-panel file. Its three sample pieces (sample-1 to sample-3) are at the front left. Use the placement map in the kit ZIP for assembly. [Five-shape kit on one plate (3MF)](https://shizuo-kaji.github.io/AlexandrovPuzzle/models/C0-T0-Q0-P0-O0-hinge-snap-cone-single-latch-60mm-1plate-double-cone.3mf) · [Five-shape kit and sample on one plate (3MF)](https://shizuo-kaji.github.io/AlexandrovPuzzle/models/C0-T0-Q0-P0-O0-hinge-snap-cone-single-latch-60mm-with-sample-1plate-double-cone.3mf) · [Double-cone hinge kit (ZIP)](https://shizuo-kaji.github.io/AlexandrovPuzzle/models/C0-T0-Q0-P0-O0-hinge-snap-cone-single-latch-60mm.zip) · [55 mm printed straight pin (3MF)](https://shizuo-kaji.github.io/AlexandrovPuzzle/models/C0-T0-Q0-P0-O0-hinge-filament-55mm.3mf) · [Printed straight pin kit (ZIP)](https://shizuo-kaji.github.io/AlexandrovPuzzle/models/C0-T0-Q0-P0-O0-hinge-filament-55mm.zip)

### Print-in-place pin

Print the flat cross with the pins captured inside their hinges. Keep the parts together in the slicer and turn supports off. Hold the center of the three-panel sample and fold each outer tab separately to test the standard and compact hinges. Fold the sheet and tape the matching outer edges together.

For the original print-in-place design, the unsupported pin span is 3.4 mm on the standard hinge and 2.6 mm on the compact hinge. Both provide about 0.73 mm of space beneath the 2 mm pin. On the minimum five-shape sheet, 15 acute panel tips end in 0.8 mm flats.

Direct downloads are available for the O1 + Q0 print-in-place kit with a 60 mm square edge. [Hinge sample (3MF)](https://shizuo-kaji.github.io/AlexandrovPuzzle/models/hinge-sample.3mf) · [Hinged sheet (3MF)](https://shizuo-kaji.github.io/AlexandrovPuzzle/models/O1-Q0-hinged-60mm.3mf) · [Kit with template and instructions (ZIP)](https://shizuo-kaji.github.io/AlexandrovPuzzle/models/O1-Q0-hinged-60mm.zip)

**With the original print-in-place pin, the smallest five-shape kit uses C0 + T0 + Q0 + P0 + O0 at a 72.1 mm square edge.** The search covers 256 pattern combinations, including mirrors. This sheet has 30 panels and 37 captive hinges. The 3MF opens rotated by about 41.43° and measures approximately 239.60 × 239.60 × 7.65 mm. [Hinged sheet (3MF)](https://shizuo-kaji.github.io/AlexandrovPuzzle/models/C0-T0-Q0-P0-O0-hinged-72.1mm.3mf) · [Kit with template and instructions (ZIP)](https://shizuo-kaji.github.io/AlexandrovPuzzle/models/C0-T0-Q0-P0-O0-hinged-72.1mm.zip)

The three-panel sample uses the same hinge height as its model. [Sample for the five-shape kit (3MF)](https://shizuo-kaji.github.io/AlexandrovPuzzle/models/hinge-sample.3mf) · [Sample for C0 + T1 + P0 + O0 (3MF)](https://shizuo-kaji.github.io/AlexandrovPuzzle/models/hinge-sample-low.3mf)

At a 150 mm square edge, all five targets (C0 + T0 + Q0 + P1 + O1) fit on one sheet with 37 panels and 50 captive hinges. The 3MF opens rotated by about 44.07° and measures 516.72 × 516.72 × 7.65 mm. The STL measures 443.8 × 593.8 mm with the cross aligned to the bed axes. [Hinged sheet (3MF)](https://shizuo-kaji.github.io/AlexandrovPuzzle/models/C0-T0-Q0-P1-O1-hinged-150mm.3mf) · [Kit with tiled templates and instructions (ZIP)](https://shizuo-kaji.github.io/AlexandrovPuzzle/models/C0-T0-Q0-P1-O1-hinged-150mm.zip)

| Combined patterns at 60 mm | Verified kit | Download |
| --- | --- | --- |
| C0 + Q0 + P1 + O1 (four shapes) | Print-in-place kit with 22 panels and 26 hinges. The exported panels were checked for intersections at 1% intervals throughout the fold into each shape. | [3MF](https://shizuo-kaji.github.io/AlexandrovPuzzle/models/C0-Q0-P1-O1-hinged-60mm.3mf) · [ZIP with templates](https://shizuo-kaji.github.io/AlexandrovPuzzle/models/C0-Q0-P1-O1-hinged-60mm.zip) |

### Sprung-cheek joint

Every crease and perimeter seam uses the same press-in joint, tested in PLA. A hub with a pin at each end presses into two rigid forks; sprung cheeks move aside and snap back over the pins. Fold in the order listed in the instructions: the panel that moves in each step carries the forks of the seams it closes, so they come straight down onto the hubs.

One sheet can serve several shapes. Every gluing joins an odd perimeter edge to an even one, so the seam joints sit where odd and even edges meet, whichever way they are glued. A joint that a shape does not use rests in a grey room cut in the edge it meets. The cube C0, tetrahedron T1, pentahedron P1m and octahedron O0m share one sheet of 25 panels from 110 mm. C0 + P1m + O0 works from 71.5 mm and fits on two P2S plates (about 1.4 h and 33 g each). The flat Q shapes are not supported.

Marks on the inner face of each panel give its number: a long slot counts 5 and a round dimple 1.

### Cone hinges & snap seams (studio default)

The studio defaults to **C0 + T1 + P1m + O0m at a 66 mm square edge**, which fits all 25 panels plus four flat-printed waist pins (two active, two spare) on a single 256 mm P2S plate with 23 mm outer margins and optional 0.20 mm corner adhesion tabs, clear of the nozzle wipe zone. It works generally across any non-Q combination or partial crease selection. Internal creases carry loose 45° print-in-place cone hinges (0.32 / 0.36 mm slope clearances, no supports needed).

When split along the waist into an upper T (18 panels) and lower domino (7 panels), a symmetric 6-knuckle barrel hinge with a center drop-in bay joins both halves cleanly: drop one flat-printed locking waist pin into the open center bay and slide it left until its tip barb clicks, then drop the second pin straight down into the remaining window and slide it right. All 14 perimeter edges carry built-in coaxial XY-spring snap seams (press shut to hold, gently pull apart to reopen—no loose perimeter pins).

Open the 3MF as placed without auto-arrange. The 8-part fit sample includes a loose left cone hinge, a 3-knuckle waist hinge with its flat waist pin, an outer 90° built-in perimeter snap, and two small pairs comparing lighter and firmer cone clearances. [Fit sample (3MF)](https://shizuo-kaji.github.io/AlexandrovPuzzle/models/hinge-rpin-sample.3mf) · [66 mm Kit (3MF)](https://shizuo-kaji.github.io/AlexandrovPuzzle/models/C0-T1-P1m-O0m-hinge-rpin-66mm.3mf) · [66 mm Kit with map and instructions (ZIP)](https://shizuo-kaji.github.io/AlexandrovPuzzle/models/C0-T1-P1m-O0m-hinge-rpin-66mm.zip)

### Tape, magnets and snap links

For the tape kit, print the 1.2 mm panels flat, arrange them on the template, and bridge the hinge gaps with thin tape. For the magnetic kit, fit disc magnets into the printed panels and sew matching magnets into short fabric bridges; the bridges detach so you can reopen the seams. For the snap kit, print the studded panels in rigid filament and the links in flexible TPU, then snap the links over the studs shown on the placement diagram.

| Combined patterns at 60 mm | Verified kit | Download |
| --- | --- | --- |
| C0 + T0 + Q0 + P1 + O1 (five shapes) | Tape kit with 37 panels. Of the 50 internal edge segments, 14 have too little mounting space for even the short original print-in-place hinge. | [3MF](https://shizuo-kaji.github.io/AlexandrovPuzzle/models/C0-T0-Q0-P1-O1-tape-60mm.3mf) · [ZIP with templates](https://shizuo-kaji.github.io/AlexandrovPuzzle/models/C0-T0-Q0-P1-O1-tape-60mm.zip) |

<img src="images/image1.jpg" height="150" alt="Hinged prototype in its flat and folded states"> <img src="images/image2.jpg" height="150" alt="Original 3D-printed prototypes assembled into different forms">

## Run locally

With Node.js 22 or later, start the development server from the repository root.

```sh
npm run dev
```

Open the studio and choose **EN** or **日本語** in the header. [Local studio](http://127.0.0.1:4173/)

Run `npm test` to check the geometry, fabrication meshes and exports. Run `npm run build` to generate the static site in `dist/`.

## References

- Kodai Takenaga and Shizuo Kaji. “Alexandrov Puzzle.” *Proceedings of Bridges 2022*, pp. 371–374. [Paper and supplement](https://archive.bridgesmathart.org/2022/bridges2022-371.html)
- A. D. Alexandrov. *Convex Polyhedra*. Springer Monographs in Mathematics, 2005. [Book](https://doi.org/10.1007/b137434)
- Anna Lubiw and Joseph O’Rourke. “When Can a Polygon Fold to a Polytope?” Smith College Technical Report 048, 1996. Presented at the AMS conference in Lawrenceville, New Jersey. [Author’s bibliography](https://www.science.smith.edu/~jorourke/papers.php)
- Erik Demaine, Martin Demaine, Anna Lubiw, Joseph O’Rourke and Irena Pashchenko. “Metamorphosis of the Cube.” *SoCG ’99*, pp. 409–410. [Paper and video](https://erikdemaine.org/papers/SoCG99v/)
- Erik D. Demaine and Joseph O’Rourke. *Geometric Folding Algorithms: Linkages, Origami, Polyhedra*. Cambridge University Press, 2007. [Book and supplementary material](https://www.gfalop.org/)
- Daniel Kane, Gregory N. Price and Erik D. Demaine. “A Pseudopolynomial Algorithm for Alexandrov’s Theorem.” *WADS 2009*, Lecture Notes in Computer Science 5664, pp. 435–446. [Paper](https://erikdemaine.org/papers/Alexandrov_WADS2009/)
