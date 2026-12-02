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

Open **Find by shape**, check the shapes you want to fold and select **Search**. The studio tries one original or mirrored pattern per shape and finds the smallest square edge supported by the print-in-place kit, from 20 to 300 mm in 0.1 mm steps. Ties favor fewer panels, then fewer hinges. Select **Use this design** to load the winning patterns and dimensions.

1. In **Pattern overlays**, select the patterns you want to build. Use the **Mirror** checkbox on each card to reflect that pattern independently. C0 is symmetric. **Find by shape** always considers both orientations of each distinct pattern. For C, T and Q it considers 1 × 4 × 4 combinations.
2. Switch **Assembly target** between the selected patterns and move the **Assembly** slider. Use **Edit creases** to try individual folds or display the seven pairs of matching seam letters A–G.
3. In **Fabrication dimensions**, the square edge defaults to the minimum that fits print-in-place hinges for the current patterns and creases. For example, O1 + Q0 shows “≥ 39.8 mm”. Editing the pattern or its creases recalculates the minimum. You can also enter a custom size. Intersections between creases divide the sheet into panels. Select **Minimum angle**, **Smallest panel** or **Closest vertices** to locate the corresponding feature on the net. Workshop warnings appear below 15°, 25 mm² and 3.2 mm, respectively.
4. In the **3D view**, select an assembly kit and switch between **Print layout** and **Assembled**. Print layout matches the orientation in the 3MF. Assembled shows the printed parts folded into the selected **Assembly target**. The print-in-place, magnet and snap kits also have a **Fit sample** view.
5. Open **Advanced** beside the net to adjust the print-in-place hinge. Side clearance controls how tightly the pin fits, end gaps control play along the pin, and extra depth underneath leaves room for a sagging bridge. The panel gap controls the spacing between neighboring plates. The sample, full kit and minimum-size search all use your settings.
6. **Share** copies a link with the crease selection, dimensions, print view and hinge settings. **Export** generates the fabrication files in your browser.

![Studio showing an octahedron and the shared crease pattern](images/studio-en.webp)

## Make the puzzle

| Export | What to do with it |
| --- | --- |
| Paper net (PDF) | Print on A4 or Letter at 100%. Large templates span several sheets. Check the scale bar, match the registration marks and tape the sheets together, then cut the outer boundary and fold along the dashed lines. A combined net includes an extra page for each target showing which creases to fold and which edges to join. |
| Folded model (STL or 3MF) | Print the assembled shape with shallow grooves marking creases and joined edges. The flat Q models are 2.4 mm thick so that the pattern is visible on both sides. |
| Print-in-place hinge kit | Print the flat cross with the pins captured inside their hinges. Keep the parts together in the slicer and turn supports off. Hold the center of the three-panel sample and fold each outer tab separately to test the standard and compact hinges. Fold the sheet and tape the matching outer edges together. |
| Tape hinge kit | Print the 1.2 mm panels flat, arrange them on the template, and bridge the hinge gaps with thin tape. |
| Magnetic bridge kit | Fit disc magnets into the printed panels and sew matching magnets into short fabric bridges. The bridges detach so you can reopen the seams. |
| Snap link kit | Print the studded panels in rigid filament and the links in flexible TPU. Snap the links over the studs indicated on the placement diagram. |

Under **Export → Assembly kit**, choose a joint and file format. The 3MF opens at actual size with all parts resting on the bed and rotated together to fit the smallest possible square footprint. The ZIP contains the STLs, full-size template and instructions in English and Japanese. Magnetic and snap kits also include placement diagrams. The print-in-place, magnetic and snap joints each have a fit sample you can download separately as a ZIP or 3MF. Open **Build guide** for the assembly sequence.

The unsupported pin span is 3.4 mm on the standard hinge and 2.6 mm on the compact hinge. Both provide about 0.73 mm of space beneath the 2 mm pin. On the minimum five-shape sheet, 15 acute panel tips end in 0.8 mm flats.

Direct downloads are available for the O1 + Q0 print-in-place kit with a 60 mm square edge. [Hinge sample (3MF)](https://shizuo-kaji.github.io/AlexandrovPuzzle/models/hinge-sample.3mf) · [Hinged sheet (3MF)](https://shizuo-kaji.github.io/AlexandrovPuzzle/models/O1-Q0-hinged-60mm.3mf) · [Kit with template and instructions (ZIP)](https://shizuo-kaji.github.io/AlexandrovPuzzle/models/O1-Q0-hinged-60mm.zip)

**The smallest five-shape kit uses C0 + T0 + Q0 + P0 + O0 at a 72.1 mm square edge.** The search covers 256 pattern combinations, including mirrors. This sheet has 30 panels and 37 captive hinges. The 3MF opens rotated by about 41.43° and measures approximately 239.60 × 239.60 × 7.65 mm. [Hinged sheet (3MF)](https://shizuo-kaji.github.io/AlexandrovPuzzle/models/C0-T0-Q0-P0-O0-hinged-72.1mm.3mf) · [Kit with template and instructions (ZIP)](https://shizuo-kaji.github.io/AlexandrovPuzzle/models/C0-T0-Q0-P0-O0-hinged-72.1mm.zip)

The three-panel sample uses the same hinge height as its model. [Sample for the five-shape kit (3MF)](https://shizuo-kaji.github.io/AlexandrovPuzzle/models/hinge-sample.3mf) · [Sample for C0 + T1 + P0 + O0 (3MF)](https://shizuo-kaji.github.io/AlexandrovPuzzle/models/hinge-sample-low.3mf)

At a 150 mm square edge, all five targets (C0 + T0 + Q0 + P1 + O1) fit on one sheet with 37 panels and 50 captive hinges. The 3MF opens rotated by about 44.07° and measures 516.72 × 516.72 × 7.65 mm. The STL measures 443.8 × 593.8 mm with the cross aligned to the bed axes. [Hinged sheet (3MF)](https://shizuo-kaji.github.io/AlexandrovPuzzle/models/C0-T0-Q0-P1-O1-hinged-150mm.3mf) · [Kit with tiled templates and instructions (ZIP)](https://shizuo-kaji.github.io/AlexandrovPuzzle/models/C0-T0-Q0-P1-O1-hinged-150mm.zip)

| Combined patterns at 60 mm | Verified kit | Download |
| --- | --- | --- |
| C0 + T0 + Q0 + P1 + O1 (five shapes) | Tape kit with 37 panels. Of the 50 internal edge segments, 14 have too little mounting space for even the short print-in-place hinge. | [3MF](https://shizuo-kaji.github.io/AlexandrovPuzzle/models/C0-T0-Q0-P1-O1-tape-60mm.3mf) · [ZIP with templates](https://shizuo-kaji.github.io/AlexandrovPuzzle/models/C0-T0-Q0-P1-O1-tape-60mm.zip) |
| C0 + Q0 + P1 + O1 (four shapes) | Print-in-place kit with 22 panels and 26 hinges. The exported panels were checked for intersections at 1% intervals throughout the fold into each shape. | [3MF](https://shizuo-kaji.github.io/AlexandrovPuzzle/models/C0-Q0-P1-O1-hinged-60mm.3mf) · [ZIP with templates](https://shizuo-kaji.github.io/AlexandrovPuzzle/models/C0-Q0-P1-O1-hinged-60mm.zip) |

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
