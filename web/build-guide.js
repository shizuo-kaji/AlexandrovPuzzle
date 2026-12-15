// Instructions use millimeters throughout. The 20 mm rule in each PDF also
// checks the alignment template used by the three flat-printed kits.
import { normalizeHingeSettings } from './hinge-settings.js';

const en = {
  paper: {
    title: 'Fold a paper model',
    materials: 'Light cardstock, a ruler, a blunt scoring tool, scissors and removable tape.',
    steps: [
      'Choose a square size and a form to assemble. For a first fold, try C0 at 40 mm. Download the PDF and print on the chosen A4 or Letter paper at 100%. Measure the 20 mm rule before cutting.',
      'For a combination, cut one cross from the combined sheet and keep the individual pattern pages as guides. Cut the solid outline. Lightly score the dashed creases with the ruler and blunt tool.',
      'Follow the simulation for one complete target. Bring the panels around the central part with the printed face outside. Keep the folds belonging only to other targets flat.',
      'Use the letters on this target’s page. Bring each pair of edges marked A–G together, endpoint to endpoint. Tape each seam as it becomes accessible. To change forms, peel off the perimeter tape, open the cross and use the next target’s page.',
    ],
    fit: 'If the rule measures anything other than 20 mm, choose actual size and print again. A partial crease selection makes a practice sheet. To close a particular form, include all its required creases.',
  },
  tape: {
    title: 'Join printed panels with tape',
    materials: 'PLA, a 0.4 mm nozzle, thin flexible tape and the actual-size paper template.',
    steps: [
      'Print the PDF at 100% and check its 20 mm rule. The flat cross spans three square widths by four. Check that this footprint fits your bed. For separate print batches, keep track of each part on the template.',
      'Open the panel STL or 3MF in your slicer at actual size and keep the supplied flat layout. Start with 0.2 mm layers and the PLA profile for your printer. Panels are 1.2 mm thick with chamfered edges facing up. Try two adjacent plates and a short hinge first.',
      'Flip the layout as a group so the smooth bed faces are up. Match the long arm and the asymmetric diagonals to the printed template. Center the plates in their outlines, keeping the designed gaps, nominally 3.2 mm.',
      'Bridge each internal gap with a strip of tape along its length on the smooth side. Stop each strip short of the corners so neighboring hinges can move. Flex the test hinge through the angle needed for your model.',
      'Follow one target’s simulation with the tape outside. Tape the seven matching A–G perimeter pairs from that target’s guide. To change forms, release the perimeter tape, lay the hinged sheet flat and fold the next crease set.',
    ],
    fit: 'If a hinge binds, restore the template spacing and reapply the strip without tension. The app flags angles under 15°, areas under 25 mm² and vertex spacing under 3.2 mm. The kit also checks the bevels and remaining panel width. Increase the square size or remove some creases if the plates are too small.',
  },
  hinge: {
    title: 'Print the sheet with its hinges already assembled',
    materials: 'One rigid filament such as PLA, an FDM printer and removable tape for the outer seams.',
    steps: [
      'Print the three-panel fit sample first. It has one standard hinge and one compact hinge at the shaft height of your design. Import the STL or 3MF as one object at 100% and keep it flat as supplied.',
      'Start with a 0.4 mm nozzle, 0.2 mm layers and supports off. In the layer preview, check that each pin bridges between its end supports and that brim lines stay outside the hinge gaps.',
      'Let the sample cool, lift all three panels together and hold the center panel. Fold each outer tab gently toward the raised hinges and reopen it. Once both turn freely and their supports stay attached, check the full sheet fits your bed and print it with the same settings.',
      'Fold toward the raised hinges following the target diagram. Leave the other creases flat. Close the matching A–G outer edges with removable tape, then release the tape to try another shape.',
    ],
    fit: 'If the sample sticks, check bridge sag, extrusion flow and first-layer spread. Use Advanced to adjust the fit, then print another sample.',
  },
  magnet: {
    title: 'Make detachable magnetic bridges',
    materials:
      'PLA panels, axially magnetized Ø4 × 1 mm discs, two-part epoxy compatible with the panels and magnet coating, thin woven fabric, needle and thread. Each bridge uses four discs, two in the plates and two in the fabric.',
    steps: [
      'Print the two-plate fit sample first. Use a 0.4 mm nozzle, 0.2 mm layers and the PLA profile, with pockets facing up. The plates are 2.0 mm thick. Each blind pocket is Ø4.3 mm and 1.1 mm deep.',
      'Dry-fit a disc. Mark one pole on a stack and separate the discs one at a time. Epoxy one disc in each panel pocket with the same pole exposed throughout. Seat the discs flush or slightly below the top and allow the epoxy to cure.',
      'Make a bridge from two layers of thin fabric, about 6 × 17 mm, with rounded ends. Stitch a closed pocket for one disc at each end, 11 mm center to center. Both ends must attract the plate magnets when the same face of the strip is down. Leave the fabric between the pockets flexible.',
      'Test the bridge across the sample’s 4.4 mm gap. Fold the plates, reopen them and peel the bridge off by one end. Once the fit works, print the full set of panels flat. Print magnet-placement.svg at 100%, lay the socketed faces up on the map and join the two sockets with the same H number at each internal fold.',
      'Fold with the bridges outside. Find your target in the table on magnet-placement.svg. For each seam A–G, connect the two E-numbered perimeter sockets in that row. Perimeter fittings are planned for targets with every crease selected. Peel those bridges off and open the sheet to choose another target.',
      'Keep loose discs and magnetic parts out of children’s reach. Inspect the stitching and adhesive before each use. If someone may have swallowed a magnet, seek immediate medical attention.',
    ],
    fit: 'If a disc sits proud, clear the pocket and check the printed diameter and depth on the sample. If a bridge lifts, verify its polarity, thin the fabric over the discs and retest. A socket-placement warning means the selected geometry needs more room. Increase the square size or simplify the crease set.',
  },
  snap: {
    title: 'Fit removable TPU snap links',
    materials:
      'PLA or PETG for the panels and TPU 95A for the links. Print the rigid panels and flexible links separately using the matching material profile.',
    steps: [
      'Print the two rigid sample plates and one TPU link first. Use a 0.4 mm nozzle, 0.2 mm layers and the material profiles for your printer. Print flat as supplied, with studs up and supports off.',
      'Check the sample dimensions. The plates are 1.2 mm thick. Each stud rises 2.0 mm above its panel, with a Ø3.0 mm stem and Ø3.9 mm head. The link is 0.8 mm thick with two Ø3.3 mm holes on 9 mm centers.',
      'Press each eye over a stud until it seats beneath the head. Flex the sample toward a full fold, reopen it and lift one eye off while supporting the stud. If the fit is tight or loose, adjust the slicer’s hole compensation on the TPU link and retest at the original center spacing.',
      'Print the full set of panels and links at actual size. Print snap-placement.svg at 100%. Arrange the panels stud-side up over their outlines, leaving the 2.8 mm gaps. Fit a link across each green line, including both pairs where a long fold has two links.',
      'Follow the simulation for a complete target with the links outside. For each seam A–G, read the two blue stud numbers in your target’s row on snap-placement.svg and link that pair. Perimeter fittings are planned for targets with every crease selected. To change shape, support each stud as you peel off the perimeter links, unfold the sheet and use the next target’s guide.',
    ],
    fit: 'The layout checks room for the studs and link eyes. If they do not fit, increase the square size or remove some creases and regenerate the files. Verify retention and release on the sample with your own filament before printing the full set.',
  },
  solid: {
    title: 'Print the finished form',
    materials:
      'An FDM printer, PLA or PETG and a slicer. The folded model is one fixed solid with recessed lines along the panel boundaries.',
    steps: [
      'Select a complete assembly target and set the square size in millimeters. Play the fold to 100% and rotate the model to check the form. Additional selected crease patterns appear as grooves on its surface.',
      'Import the finished 3MF at 100%, or select millimeters when importing the STL. It opens with a broad panel on the bed. Start with a 0.4 mm nozzle, 0.2 mm layers and your usual material profile. Inspect the first layer, the grooves and the overhangs in the slicer preview.',
      'Use a brim if the contact area needs more adhesion and add supports where the preview indicates unsupported overhangs. Print, let the bed cool and remove the model. The Q targets are two-sided, 2.4 mm thick reliefs of the flat folded form.',
    ],
    fit: 'The groove shoulders extend about 0.65 mm into each panel and narrow near small tips. If the slicer loses fine lines, increase the square size in the studio or reduce the overlays, then export again. The separate assembly kits provide movable hinges.',
  },
};

const ja = {
  paper: {
    title: '紙で折る',
    materials: '薄手の工作用紙、定規、先の丸いヘラ、はさみ、はがせるテープ。',
    steps: [
      '正方形の一辺と組み立てる形を選びます。初めてなら一辺40 mmの立方体 C0 から試せます。PDFを指定のA4またはレター用紙に原寸（100%）で印刷し、目盛りの両端が20 mmあることを定規で確かめます。',
      '複数の図を重ねた場合は、重ね図から十字形を1枚切り出し、各パターンのページを手元に置きます。外周の実線に沿って切り、破線には定規とヘラで軽く折り筋をつけます。',
      '組み立てる形のシミュレーションを見ながら、印字面が外側になるよう中央から折り起こします。ほかの形で使う折り筋は平らに保ちます。',
      'その形のページで A〜G の記号を確認し、同じ文字の辺の両端をそろえ、合わせやすい順にテープで留めます。折り替えるときは外周のテープをはがして十字形に戻し、次の形の図を使います。',
    ],
    fit: '目盛りが20 mmにならないときは「実際のサイズ」を選んで刷り直してください。折り線を一部だけ選んだ図は折り方の試作に使えます。立体を閉じるには、その形に必要な折り線をすべて含めます。',
  },
  tape: {
    title: 'テープでパネルをつなぐ',
    materials: 'PLA、0.4 mmノズル、薄くしなやかなテープ、原寸の型紙。',
    steps: [
      '型紙を100%で印刷し、20 mmの目盛りを確認します。十字形の外寸は正方形の一辺の横3倍・縦4倍です。造形台に収まるか確かめ、分けて印刷する場合は各部品の位置を型紙に控えます。',
      'パネルのSTLまたは3MFを原寸で読み込み、配置を保って平置きします。まずPLA用の設定と積層0.2 mmで、隣り合う2枚を試し刷りします。厚さは1.2 mmで、角を落とした面が上になります。',
      '配置全体を裏返して造形台に接していた平滑面を上にします。長い腕と左右非対称の斜線を型紙に合わせ、各パネルを輪郭の中央に置きます。パネル間のすき間は標準3.2 mmです。',
      '平滑面に、各すき間をまたいで折り線に沿うテープを貼ります。端を頂点の少し手前で止めると、隣のヒンジも動かせます。試した2枚を必要な角度まで折ってから、全体をつなぎます。',
      'テープ面を外側にして、目標の形のシミュレーションに沿って折ります。その形の図を見て A〜G の同じ文字の辺をテープで留めます。折り替えるときは外周だけをはがし、平らに戻します。',
    ],
    fit: '折りが固いときは型紙どおりのすき間を取り、テープを引っ張らずに貼り直します。画面の注意の目安は内角15°、面積25 mm²、頂点間隔3.2 mm未満です。キットの出力時には面取り後の幅も調べます。部品が小さすぎる場合は一辺を長くするか、折り線を減らします。',
  },
  hinge: {
    title: 'ヒンジが組み付いたシートを一度に印刷する',
    materials: 'PLAなどの硬質フィラメント1種類、FDMプリンター、外周を留めるためのはがせるテープ。',
    steps: [
      'まず3枚のパネルがつながった試験片を印刷します。標準ヒンジと短いヒンジが1個ずつあり、軸の高さは選択中の設計と同じです。STLまたは3MF全体を1個のオブジェクトとして原寸で読み込み、平置きの向きを保ちます。',
      'ノズル径0.4 mm・積層0.2 mmを目安に、サポートをオフにします。スライス後のプレビューで、両方の軸が両端の支持部を橋渡しし、ヒンジのすき間にブリムが入っていないことを確かめます。',
      '造形台が冷めたら3枚を一緒に外し、中央のパネルを持ちます。左右のつまみを片方ずつ、ヒンジの出っ張りがある側へそっと折って戻します。両方が滑らかに動き、軸の支持部が外れなければ、本体が造形台に収まることを確かめて同じ設定で印刷します。',
      '選んだ形の図に沿って、出っ張りを内側にして折ります。他の形に使う折り線は平らに保ちます。外周の同じ記号 A〜G の辺をテープで留めます。折り替えるときは外周のテープをはがします。',
    ],
    fit: '試験片が固いときは、軸の垂れ、押出量、初層の広がりを確認します。詳細設定で寸法を調整して、試験片をもう一度印刷できます。',
  },
  magnet: {
    title: '布と磁石で着脱式のヒンジを作る',
    materials:
      'PLAパネル、厚み方向に着磁した直径4 mm・厚さ1 mmの円板磁石、パネル材と磁石の表面に使える二液エポキシ接着剤、薄い織布、針と糸。布のブリッジ1本につき、布側とパネル側に各2個の磁石を使います。',
    steps: [
      'まず2枚組の試験片を、くぼみを上にして印刷します。PLA用の設定で、ノズル径0.4 mm・積層0.2 mmが出発点です。パネルは厚さ2.0 mm、くぼみは直径4.3 mm・深さ1.1 mmです。',
      '磁石が入るか仮合わせします。重ねた磁石の片方の極に印をつけ、1個ずつ横にずらして外します。全パネルで同じ極が表に出るように1個ずつ接着し、パネル面から突き出さない位置で硬化させます。',
      '幅約6 mm・長さ約17 mmの薄い布を2枚重ね、両端を丸くします。磁石の中心間を11 mmにとり、両端に1個ずつ入れて、端ごとに袋を縫い閉じます。布の同じ面をパネルに向けたとき、両端とも吸着する向きです。中央は曲がるように残します。',
      '試験片の4.4 mmのすき間を布でつなぎ、折る・開く・布を片側からはがす動作を試します。保持できたら全体を平置きで印刷します。magnet-placement.svg を100%で印刷し、くぼみを上にして配置図に並べます。内側の折り線では、同じH番号の2か所を布でつなぎます。',
      '布が外側になるように折り、配置図の表で作る形の行を見ます。A〜G の接合ごとに、指定された2つのE番号のくぼみを布でつなぎます。外周の接合位置は、折り線をすべて選んだ形について用意されます。外周の布を片側からはがし、十字形に戻すと別の形に折り替えられます。',
      '小さな磁石と磁石入りの部品は子どもの手が届かない所に保管し、使う前に縫い目と接着を確かめます。磁石を飲み込んだ疑いがあるときはすぐに医療機関を受診してください。',
    ],
    fit: '磁石が浮くときはくぼみの異物を除き、試験片の内径と深さを測ります。吸着が弱いときは両端の極性を確かめ、磁石を覆う布を薄くして再度試します。くぼみを配置できない場合は、一辺を長くするか折り線を減らします。',
  },
  snap: {
    title: 'TPUリンクをボタンにはめる',
    materials:
      'パネル用のPLAまたはPETGと、リンク用の硬度95AのTPU。硬いパネルと柔らかいリンクは、それぞれの材料に合わせて別々に印刷します。',
    steps: [
      'はじめに硬い試験片2枚とTPUリンク1本を印刷します。ノズル径0.4 mm・積層0.2 mmを目安に材料別の設定を使い、支え材をオフにして平置きします。パネルのボタンは上向きです。',
      '試験片の寸法を確かめます。パネル厚は1.2 mm。ボタンは根元の軸径3.0 mm、頭の最大径3.9 mm、パネル面からの高さ2.0 mmです。リンクは厚さ0.8 mmで、直径3.3 mmの穴が中心間隔9 mmで開いています。',
      'リンクの穴をひとつずつボタンの頭の下まではめます。試験片を深く折ってから開き、ボタンを支えて片方の穴をめくり外します。固すぎるときはTPU側の穴を少し広げ、緩いときは少し狭めるよう穴径を補正し、中心間隔を保って試し刷りします。',
      '全体のパネルとリンクをmm単位で印刷します。snap-placement.svg を100%で印刷し、ボタンを上にして配置図に合わせます。パネル間に2.8 mmのすき間を残し、緑の線1本につきリンクを1本はめます。長い折り線に2組のボタンがある場合は両方をつなぎます。',
      'リンクが外側になるようシミュレーションに沿って折ります。配置図の表で作る形の行を見ます。A〜G の接合ごとに、指定された2つの青い番号のボタンをリンクでつなぎます。外周の接合位置は、折り線をすべて選んだ形について用意されます。折り替えるときは外周のボタンを支えながらリンクを片端ずつ外し、平らに戻します。',
    ],
    fit: '出力時にはボタンとリンクの穴の周りに必要な余白を調べます。収まらない場合は一辺を長くするか折り線を減らし、再出力してください。実際の保持力と着脱の固さは、全体を刷る前に使用するフィラメントで試します。',
  },
  solid: {
    title: '完成形を一体で印刷する',
    materials:
      'FDMプリンター、PLAまたはPETG、スライサー。完成模型にはパネルの境界が溝として入っています。',
    steps: [
      '目標の形の折り線をすべて選び、正方形の一辺をmm単位で指定します。組み立てを100%まで進め、回転して仕上がりの形を確認します。重ねたほかのパターンの折り線も表面に刻まれます。',
      '完成模型の3MFを原寸で読み込みます。STLを使う場合は単位をmmにします。広い面が造形台に接する向きで開きます。ノズル径0.4 mm・積層0.2 mmを目安に材料別の設定を使い、スライス後に最初の層、溝、張り出しを確認します。',
      '接地面が小さい場合はブリムを付け、張り出しに支えが必要ならサポートを追加します。印刷後は造形台が冷めてから外します。平らな二重被覆四角形のQ系は、表裏に折り線のある厚さ2.4 mmの板として出力されます。',
    ],
    fit: '溝はパネル境界から片側約0.65 mmの幅を使い、小さい角では幅が狭くなります。スライス後に細い線が消える場合は、一辺を長くするか重ねる線を減らして再出力します。折って遊ぶ模型には、ヒンジを備えた組み立てキットを使います。',
  },
};

function coneSnapGuide(lang, { boreOffset }) {
  if (lang === 'ja') return {
    title: '一本の両端円錐軸を二つの座にはめる',
    materials: 'FDMプリンターとフィラメント1種類。ヒンジの円錐・座と外周の留め具は、すべてパネルの一部として印刷します。',
    steps: [
      '試験片の3MFを原寸で開き、3枚を平らな面が下のまま印刷します。パネル2を中央に置き、長いヒンジにパネル1、短いヒンジにパネル3を並べます。ZIPの sample-hinge-placement.svg でも位置を確認できます。',
      '幅広い根元から出た一本の軸を、相手のパネルの二つの座の間に合わせます。ヒンジのすぐ近くを持ち、軸をまっすぐ押し込みます。受けが外側に少し開いて戻り、両端の円錐がそれぞれの座に収まります。',
      '試験片を開閉して、両端がはまったままか、円錐座の根元に割れや白化が生じていないかを確かめます。中央のパネルを持ち、左右のつまみを片方ずつ45°、次に90°に折り、手を離して角度が保てるか確認します。',
      'パネル2を底にして左右のパネルを折り、断面を直角二等辺三角形にします。パネル1の突起をパネル3の切り欠きに合わせ、留め具の近くを持って頂部の辺を押し合わせ、切り欠きの側壁にある山を突起のくぼみにはめます。手を放しても辺が閉じているかを確認し、同じ位置を持って両側を開きます。',
      '試験片で組み付けと保持力を確認した設定で本体を印刷します。3MFは番号付きのパネルを平置きにしてあります。造形台に収まるときは配置を保ち、原寸でレイヤーごとに印刷します。hinge-placement.svg の番号に従って隣り合うパネルを取り付け、完成形の図に従って折ります。',
      '配置図の表で、完成形ごとに留める辺の文字とパネル番号を確認します。塗り丸の突起を白丸の切り欠きに合わせ、突起の先端を切り欠きに入れ、留め具の近くを持ち、辺がそろって山がくぼみに入るまで押し合わせます。',
      '折り替えるときは、留め具の近くで両パネルを持ち、突起が切り欠きの入口を抜ける向きに辺を開きます。',
    ],
    fit: `円錐座の入口の直径補正は ${boreOffset} mm です。はめ込みが固いときは、設定範囲内で補正を0.05 mm大きくして試験片を刷り直します。緩いときは両側の着座を確認し、補正を下げる余地があれば0.05 mm小さくします。`,
  };
  return {
    title: 'Seat the double-ended pivot in the two sockets',
    materials: 'An FDM printer and one filament. The hinge cones, sockets and perimeter latches all print as part of the panels.',
    steps: [
      'Open the sample 3MF at actual size and print the three panels flat side down. Place panel 2 in the middle, with panel 1 at its long hinge and panel 3 at its short hinge. The ZIP includes sample-hinge-placement.svg showing these positions.',
      'Align the wide hub between the two sockets on the neighboring panel. Hold both panels near the hinge and press the hub straight in. The sockets spread outward, then spring back over the two cone tips.',
      'Open and close the sample. Check that both cones stay engaged and that the socket roots show no cracking or whitening. Hold the center panel and release each tab at 45°, then at 90°, to see whether it holds its angle.',
      'With panel 2 as the base, fold panels 1 and 3 to make a right triangle. Align the tab on panel 1 with the notch on panel 3. Hold both panels near the catch and press the edges together until the bump seats in the recess on the tab. Release them to see if the top stays closed, then hold the same edges and pull them apart.',
      'Print the full kit with the settings that worked on the sample. The numbered panels in the 3MF lie flat. If the layout fits your bed, keep it as supplied and print by layer at full scale. Match the panel numbers on hinge-placement.svg, snap the neighbors together and follow the target diagram to fold.',
      'Find the seam letters and panel numbers for your shape in the placement table. Guide the tip of the tab (filled circle) into the notch (open circle). Press near the fitting until the edges meet and the bump on the spring wall seats in the recess.',
      'To reopen a seam, hold the panels near the catch and pull the tab back out through the mouth of the notch.',
    ],
    fit: `The diameter offset at the socket mouth is ${boreOffset} mm. If the snap takes too much force, try a 0.05 mm larger offset within the available range. If it is loose, check both seats and try a 0.05 mm smaller offset if the range allows. Print another sample before making the full kit.`,
  };
}

function sprungCheekGuide(lang) {
  if (lang === 'ja') return {
    title: 'ばね頬継手で折り線と外周の辺を留める',
    materials: 'FDMプリンターとフィラメント1種類（PLAで試作済み）。継手はすべてパネルの一部として印刷します。',
    steps: [
      '試験片の3MFを原寸で開き、4枚を平らな面を下にしたまま、サポートなしで印刷します。後ろの辺の切り欠きの数が組の番号です。1組目が折り線用、2組目が外周の辺用で、外周用はばね頬の逃げ幅が大きくなっています。',
      'ハブ（両端にピンの付いた円筒）のある板を、相手の板の二つのフォークの間に上から合わせ、まっすぐ押し込みます。ばね頬が横に逃げてから戻り、ピンを留めます。',
      '0°から180°まで開閉して、引っかかりがないか、真上に引いて外れないかを確かめます。外すときは、ばね頬の45°の面を爪で外へ押しながらハブを持ち上げます。',
      '本体の3MFを原寸で、外側の面を下にしたまま印刷します。パネルの名前（例：QBP7）は展開図の記号3文字と番号で、番号は内側の面のくぼみで表します。長いくぼみが5、丸いくぼみが1です（7なら長いくぼみ1つと丸いくぼみ2つ）。名前は3MFの部品名、配置図、折る順番と同じです。',
      'ZIPの hinge-placement.svg のとおりにパネルを並べ、黒丸のハブを点線の枠のフォークに押し込んで、すべての折り線をつなぎます。平らなうちはどの順でもかまいません。',
      'ZIPの説明書（BUILD-ja.txt）の「折る順番」に書いたパネルを机に置き、その順に折り線を一つずつ折ります。各手順で動かすパネルに、そこで閉じる外周の辺のフォークが付いています。ヒンジを回して閉じると、フォークがハブにまっすぐかぶさり、最後にばね頬が戻って留まります。順番を変えると、フォークがハブに斜めに当たって入りにくくなります。',
    ],
    fit: 'ピン径2 mm、掛かり代0.65 mm、ばねの脚0.9 × 11 mm（2本）の、試作で確かめた寸法に固定しています。脚は壁の線2本分の幅なので、スライサーの壁の線幅は0.42 mm前後にします。押し込みが固すぎたり緩すぎたりするときは、まず試験片で材料とスライス設定を確かめてください。',
  };
  return {
    title: 'Join creases and seams with sprung-cheek joints',
    materials: 'An FDM printer and one filament (tested in PLA). Every joint prints as part of its panel.',
    steps: [
      'Open the sample 3MF at actual size and print the four leaves flat side down without supports. The number of notches in the back edge is the pair number. Pair 1 is the crease joint and pair 2 the seam joint, whose cheeks travel further.',
      'Hold the leaf with the hub (a cylinder with a pin at each end) over the two forks of the other leaf and press it straight down. The sprung cheeks move aside and snap back over the pins.',
      'Open and close the pair from 0° to 180°. Check that it turns without catching and stays on when pulled straight up. To take it apart, push the 45° face of a cheek outwards with a fingernail and lift the hub.',
      'Print the kit 3MF at actual size with the outer faces on the bed. A panel name such as QBP7 is the three-letter mark of the net and a number. The marks on the inner face give the number: a long slot counts 5 and a round dimple 1, so 7 has one slot and two dimples. The names match the 3MF part names, the map and the folding order.',
      'Lay the panels out as in hinge-placement.svg in the ZIP and press each hub (black dot) into the forks in the dashed box to join every crease. While the sheet is flat, any order works.',
      'Keep the panel named in the folding order in BUILD-en.txt in the ZIP on the table and fold the creases one at a time in that order. The panel that moves in each step carries the forks of the seams it closes. As it turns, the forks come straight down onto the hubs and the cheeks snap back at the end. In another order the forks meet the hubs at an angle.',
    ],
    fit: 'The joint keeps the dimensions tested in print: a 2 mm pin, 0.65 mm engagement and two 0.9 × 11 mm spring legs. Each leg is two wall lines wide, so keep the wall line width near 0.42 mm. If the joint is too stiff or too loose, check the material and slicer settings on the sample first.',
  };
}

function rpinGuide(lang, settings = {}) {
  const twoPlate = settings.plateLayout === 'two-plate';
  const compact = settings.coneProfile !== 'standard';
  const ears = settings.mouseEars !== 'off';
  if (lang === 'ja') return {
    title: '軽めの45°円錐ヒンジを一体印刷し、腰は差し込みピン・外周は一体スナップで留める',
    materials: `FDMプリンター（256 mm角プレート）とPLA 1種類。2分割時は腰連結用の差し込みピン4本（使用2本＋予備2本）が同じプレートに含まれ、外周の仮止めは別部品なしの一体スナップです。${twoPlate ? 'plate-1（上部）と plate-2（下部＋腰ピン）の2枚のプレートに中央配置で分かれています。' : '全パネルと腰ピンが1枚のプレートに収まります。'}`,
    steps: [
      '試験片の3MFを原寸で開き、配置を変えずにサポートなしで印刷します。3枚組の左が軽めの45°円錐ヒンジ、右が差し込み式の腰ヒンジ（3節軸受け）で、近くに平置きの腰ピンが1本あります。上の小さな2組は円錐ヒンジの摩擦の比較用（切り欠き1つ＝さらに軽め、3つ＝やや強め）です。',
      '試験片の中央の窓から腰ピンを差し込んで右の軸受けへ押し込み、カチッと留まる強さを確かめます。次に左右を折って頂部（90°）の外周スナップが噛み合って仮止めできること・指で引けば外せること、左の円錐ヒンジが軽く回ることを確認します。',
      `本体の3MF${twoPlate ? '（plate-1.3mf と plate-2.3mf）' : ''}を原寸で開き、自動配置を使わずにそのまま印刷します。P2S のノズル拭き取り域を避け${twoPlate ? '、2プレートともベッド中央に広い余白を取った配置です。' : 'た配置です。'}${ears ? '外周の丸い剥がれ防止タブ（0.20 mm）は印刷後に手で折り取ります。' : ''}`,
      'プレートから外したら、折り線ごとに円錐ヒンジを少しずつ動かしてなじませます。どの折り線も内側にだけ曲がります。',
      'シートが上下2枚のハーフシートに分かれている場合（2分割時）は、机に平らに置いて腰の軸受けを一直線に合わせ、中央の窓から腰ピンを1本落として左の3節軸受けへカチッと奥までスライドさせ、続けてもう1本を同じ窓から落として右の3節軸受けへスライドさせます（計2本使用・残り2本は予備）。',
      '形を選んで折り、説明書の表に従って、向き合う奇数番（橙：ばね受け）と偶数番（青：突起）の辺を押し合わせてパチンと仮止めします。外すときは辺の近くを持って軽く開きます。',
    ],
    fit: `ヒンジ仕様：${compact ? '標準66 mm仕様の円錐ヒンジ（幅7.3 mm・すき間緩和版）' : '大型円錐ヒンジ（幅8.9 mm・すき間緩和版）'}＋腰・左右対称6節差し込みピン（高さ1.96 mm平置き印刷）＋外周一体スナップ、板厚2.0 mm。PLA・0.20 mm層・サポートなしを想定しています。外周が剥がれやすい場合は Aux ファンを OFF（0%）にし、プレート外周を中性洗剤で洗って印刷してください。`,
  };
  return {
    title: 'Loose print-in-place 45° cone hinges, insertable twin waist pins & pinless seam snaps',
    materials: `An FDM printer (256 mm plate) and one PLA filament. When split into 2 half-sheets, 4 flat-printed waist pins (2 active + 2 spare) print on the plate; perimeter seams need zero loose parts. ${twoPlate ? 'Parts split cleanly onto plate-1 (upper half-sheet) and plate-2 (lower half-sheet + pins), centered away from the rim.' : 'All panels and waist pins print together on one plate.'}`,
    steps: [
      'Open the sample 3MF at actual size and print as laid out, without supports. The 3-panel test piece has a loose 45° cone hinge on the left, a 3-knuckle insertable waist hinge on the right, and a flat waist pin beside it. Two small pairs test cone clearance (1 notch extra light, 3 notches medium).',
      'Drop the sample waist pin into the right hinge window and slide it through all 3 knuckles until the tip barb clicks into place. Fold both sides up 135° to test the loose cone hinge and the 90° built-in perimeter snap.',
      `Open the kit 3MF${twoPlate ? ' files (plate-1.3mf and plate-2.3mf)' : ''} at actual size without auto-arrange. The layout clears the P2S nozzle wipe zone. ${ears ? 'Snap off the thin 0.20 mm corner adhesion tabs cleanly after printing.' : ''}`,
      'After removing the sheet from the bed, flex each cone hinge gently to break it free. Every crease folds inwards only.',
      'If your kit printed as two half-sheets, align them flat at the waist crease, drop one waist pin into the open center bay and slide it left into the 3-knuckle bank until it clicks; then drop the second pin into the remaining bay opening and slide it right until it clicks (2 active + 2 spare pins included).',
      'Fold a shape and, as in the table of the instructions, press each odd edge (orange XY-spring) onto its matching even edge (blue cone hub) until it clicks shut. Pull gently apart near the joint to reopen and refold.',
    ],
    fit: `Hinge profile: ${compact ? 'standard 66 mm loose cones (7.3 mm span)' : 'large loose cones (8.9 mm span)'} + symmetric 6-knuckle twin-pin waist + built-in seam snaps on 2.0 mm panels. Assumes PLA, 0.20 mm layers and no supports. For best outer adhesion on a P2S, turn the Aux fan off (0%) and wash the plate edges with dish soap.`,
  };
}

function straightPinGuide(lang, { boreOffset }) {
  if (lang === 'ja') return {
    title: '印刷した円筒ピンで折り角を保持する',
    materials: 'FDMプリンター、パネルとピンを印刷するフィラメント1種類。',
    steps: [
      '試験片だけを書き出し、パネルの並びを保って造形台の中央に置きます。パネルとピンを同じ材料で、平らな面を下にして原寸・サポートなしで印刷します。試験片の配置はZIPの sample-hinge-placement.svg で確認できます。',
      'パネルを並べ、配置図の番号を見て直径1.75 mmの円筒ピンを対応する軸受けに通します。どちらの端からも挿入できます。',
      '軸の端から差す余地がない箇所は、パネルの裏を支えて上の開口から順にはめ込みます。試験片の中央を持ち、左右のつまみを1つずつ45°、次に90°に折って手を離し、その角度にとどまるかを確かめます。',
      '保持力を確認したら同じ設定で本体を印刷します。ZIPの hinge-placement.svg で各折り線に対応するピンの番号を確かめて取り付け、完成形の図に従って折ります。持ち運びのために外周も仮留めしたいときは、同じ文字 A〜G の辺をはがせるテープで留めます。',
    ],
    fit: `板厚は1.2 mm、パネル間隔は4.2 mm、今回の軸受けの直径補正は ${boreOffset} mm です。` +
      'きつくて折れない場合は「詳細設定」で補正を0.05 mm大きくし、角度が戻る場合は0.05 mm小さくして試験片を刷り直します。',
  };
  return {
    title: 'Hold a fold with printed straight pins',
    materials: 'An FDM printer and one filament for both panels and pins.',
    steps: [
      'Export the fit sample. Center the panel group on the bed, keeping its panels together. Print the panels and pins in the same material at actual size, with their flat faces on the bed and supports off. The ZIP includes the sample layout in sample-hinge-placement.svg.',
      'Line up the panels and match each printed 1.75 mm straight pin to its joint on the map. Insert the pin through the knuckles from either end.',
      'Where the end is blocked, support the panels and press the pin into the openings from above, one knuckle at a time. Hold the middle panel of the sample, fold each tab to 45°, then to 90°, and let go to see whether it stays in place.',
      'Print the sheet with the same settings. Use hinge-placement.svg in the ZIP to match each pin to its joint. Install the pins and fold according to the target diagram. If you want to secure the perimeter for transport, join the matching A–G edges temporarily with removable tape.',
    ],
    fit: `The panels are 1.2 mm thick with a 4.2 mm gap. The bore diameter offset for this export is ${boreOffset} mm. ` +
      'If the sample binds, raise the offset by 0.05 mm in Advanced. If the fold drifts, lower it by 0.05 mm and print the sample again.',
  };
}

export function guideSection(method, lang = 'en', hingeSettings) {
  const guide = (lang === 'ja' ? ja : en)[method];
  if (!guide) throw new RangeError('Unknown build method ' + method);
  if (method === 'hinge') {
    const settings = normalizeHingeSettings(hingeSettings);
    if (settings.style === 'cone') return coneSnapGuide(lang, settings);
    if (settings.style === 'filament') return straightPinGuide(lang, settings);
    if (settings.style === 'sprung') return sprungCheekGuide(lang);
    if (settings.style === 'rpin') return rpinGuide(lang, settings);
    const { radialClearance, axialGap, bottomRelief, panelGap } = settings;
    const fit = lang === 'ja'
      ? `軸径は2 mm、軸の横のすき間は片側 ${radialClearance} mm、受けの端のすき間は片側 ${axialGap} mmです。受けの穴は下向きに ${bottomRelief} mm深くしています。パネル間のすき間は ${panelGap} mmです。`
      : `The 2 mm pin has ${radialClearance} mm of clearance on each side and a ${axialGap} mm gap at each end of the sleeve. The bore has ${bottomRelief} mm of extra depth below the shaft. The panels are spaced ${panelGap} mm apart. `;
    return { ...guide, fit: fit + guide.fit };
  }
  return guide;
}

export function instructionsText(method, lang, details = {}) {
  const jp = lang === 'ja',
    guide = guideSection(method, lang, details.hingeSettings);
  const lines = ['Alexandrov Puzzle — ' + guide.title, ''];
  if (details.coupon) lines.push(jp ? '実寸の接合試験片' : 'Actual-size joint sample');
  const id = (p) => (typeof p === 'string' ? p : p?.id);
  if (!details.coupon) {
    const patterns = details.patterns?.length ? details.patterns : details.pattern;
    if (patterns) {
      const names = Array.isArray(patterns) ? patterns.map(id).join(' + ') : id(patterns);
      lines.push((jp ? '展開図　' : 'Net · ') + names);
    }
    if (Array.isArray(details.completeTargets)) {
      const complete = details.completeTargets.map(id).join(', ') || (jp ? 'なし' : 'None');
      lines.push((jp ? '全折り線を選んだ形　' : 'Targets with all creases · ') + complete);
    }
    if (details.edgeMm != null)
      lines.push((jp ? '正方形の一辺　' : 'Square edge · ') + details.edgeMm + ' mm');
    if (details.paper) lines.push((jp ? '用紙　' : 'Paper · ') + details.paper);
  }
  if (details.files?.length)
    lines.push('', jp ? '同梱の製作ファイル' : 'Fabrication files', ...details.files);
  const sprung = method === 'hinge' && details.hingeSettings?.style === 'sprung';
  const rpin = method === 'hinge' && details.hingeSettings?.style === 'rpin';
  const counts = [
    ['panelCount', 'パネル', 'Panels'],
    sprung ? ['hingeCount', '折り線の継手', 'Crease joints']
      : rpin ? ['hingeCount', '一体印刷の円錐ヒンジ', 'Print-in-place cone hinges'] : ['hingeCount', '軸ヒンジ', 'Pin hinges'],
    rpin ? ['seamJointCount', '一体スナップで留める外周の辺の組', 'Edge pairs with built-in snaps'] : ['seamJointCount', '外周の辺の継手', 'Seam joints'],
    ['waistPinCount', '腰の差し込みピン（使用2＋予備2）', 'Insertable waist pins (2 active + 2 spare)'],
    ['pocketCount', 'パネルの磁石用くぼみ', 'Panel pockets'],
    ['bridgeCount', '布のブリッジ', 'Fabric bridges'],
    ['magnetCount', '円板磁石の総数', 'Total discs'],
    ['hingeLinks', '折り線用TPUリンク', 'Internal TPU links'],
    ['seamLinks', '外周用TPUリンク', 'Perimeter TPU links'],
  ];
  for (const [key, labelJa, labelEn] of counts) {
    if (Number.isFinite(details[key])) lines.push((jp ? labelJa + '　' : labelEn + ' · ') + details[key]);
  }
  if (details.panelCode && !details.coupon) {
    const last = details.panelCode + (details.panelCount ?? '');
    lines.push(jp
      ? `パネルの名前　${details.panelCode}1〜${last}（${details.panelCode} はこの展開図の記号。番号は展開図の上の行から、各行の左から右へ。3MFの部品名と同じです）`
      : `Panel names · ${details.panelCode}1 to ${last} (${details.panelCode} marks this net; numbers run along the rows of the net from the top, left to right, as in the 3MF part names)`);
  }
  const cone = method === 'hinge' && details.hingeSettings?.style === 'cone';
  if (cone && !details.coupon) {
    const latches = details.seamLatches ?? [];
    const targets = details.completeTargets?.map(id) ?? [...new Set(latches.map((c) => c.target))];
    for (const target of targets) {
      const labels = latches.filter((c) => c.target === target).map((c) => c.label);
      const positions = labels.length ? ' (' + labels.join(', ') + ')' : '';
      lines.push((jp ? 'パネル一体型の外周留め　' : 'Built-in perimeter latches · ') + target + ' · ' + labels.length + positions);
    }
  }
  lines.push('', jp ? '用意するもの' : 'Materials', guide.materials, '', jp ? '作り方' : 'Assembly');
  const steps = details.coupon && (cone || sprung || rpin) ? guide.steps.slice(0, cone ? 4 : sprung ? 3 : 2) : guide.steps;
  steps.forEach((step, i) => lines.push(i + 1 + '. ' + step, ''));
  const foldList = (steps) => steps.forEach(({ crease, panel, closes }, i) => {
    const seams = closes.length ? (jp ? '外周の辺 ' + closes.join('、') + ' が閉じます。' : ' Closes seam' +
      (closes.length > 1 ? 's ' : ' ') + closes.join(', ') + '.') : '';
    lines.push(i + 1 + '. ' + (jp ? `折り線 ${crease} で ${panel} を折ります。${seams}` : `Fold ${panel} on crease ${crease}.${seams}`));
  });
  if (sprung && details.foldStepsByTarget?.length > 1) {
    lines.push(jp ? '一枚で作れる形' : 'One sheet, several shapes', jp
      ? '外周の辺の継手は、奇数番の辺と偶数番の辺がどう貼り合わされても向き合う位置に置いてあります。ある形で使わない継手は、向かい合う辺の灰色の逃げに収まります。どの辺とどの辺を貼り合わせるかが、このパズルの問いです。次の折る順番はその答えでもあります。外周の辺 1-2 は、辺1と辺2の貼り合わせです。'
      : 'The seam joints sit where odd and even perimeter edges meet, whichever way they are glued. A joint that a shape does not use rests in the grey room cut in the edge it meets. Which edges to glue together is the puzzle; the folding orders below also give the answers. Seam 1-2 joins edges 1 and 2.', '');
    for (const { target, fixed, steps } of details.foldStepsByTarget) {
      lines.push(jp ? `折る順番：${target}（${fixed}を机に置いたまま）` : `Folding order for ${target} (${fixed} stays on the table)`);
      foldList(steps);
      lines.push('');
    }
    lines.push(jp ? '動かすパネルの先につながるパネルも一緒に動きます。' : 'Panels attached beyond the moving panel move with it.', jp
      ? '別の形に組み替えるときは、閉じた外周の辺を閉じた順とは逆に外して平らに戻します。外すときは、ばね頬の45°の面を爪で外へ押しながらハブを持ち上げます。折り線の継手はつないだままでかまいません。'
      : 'To change to another shape, open the closed seams in the reverse order and lay the sheet flat. To open a seam, push the 45° face of a cheek outwards with a fingernail and lift the hub. The crease joints stay joined.', '');
  } else if (sprung && details.foldSteps?.length) {
    lines.push(jp ? `折る順番（${details.fixedPanel}を机に置いたまま）` : `Folding order (${details.fixedPanel} stays on the table)`);
    foldList(details.foldSteps);
    lines.push(jp ? '動かすパネルの先につながるパネルも一緒に動きます。' : 'Panels attached beyond the moving panel move with it.', '');
  }
  if (rpin && details.seamPairsByTarget?.length) {
    if (details.waistPair) lines.push((jp ? '腰の差し込みピン連結（使用2本＋予備2本）　' : 'Insertable waist pin joint (2 active + 2 spare) · ') + details.waistPair, '');
    lines.push(jp ? 'スナップで留める外周の辺の組（記号の後はばね側と突起側の辺）' : 'Edges closed by built-in snaps (each label gives spring and hub edge)');
    for (const { target, pairs } of details.seamPairsByTarget) lines.push(target + (jp ? '　' + pairs.join('、') : ' · ' + pairs.join(', ')));
    lines.push('');
  }
  lines.push(jp ? '寸法と試作' : 'Fit and calibration', guide.fit);
  return lines.join('\n') + '\n';
}
