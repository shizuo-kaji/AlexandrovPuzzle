# Alexandrov Puzzle

**[GitHub Pages でパズルを開く](https://shizuo-kaji.github.io/AlexandrovPuzzle/?lang=ja)**

[English](README.md) · **日本語**

6個の正方形でできた十字形から、いくつの形を作れるでしょうか。「アレクサンドロフパズル」では、ヒンジでつながった同じ1枚のシートを5種類の形に折り替えられます。このアプリでは、ブラウザ上で折り線を組み合わせてシートを設計し、折り方を確かめ、紙や3Dプリンタで実物を作れます。[原論文（Bridges 2022）](https://archive.bridgesmathart.org/2022/bridges2022-371.html)

<img src="images/image0.jpg" width="560" alt="十字形に開いたパズルと、そこから折ってできる形">

## パズルのしくみ

十字形の外周には、正方形の一辺と同じ長さの辺が14本あります。パズルの課題は、どの辺を対にして貼り合わせ、どこを折れば目的の形になるかを見つけることです。アレクサンドロフの貼り合わせ定理によれば、貼り合わせた面が球面と同相で、各点に集まる角の和が360°以下なら、その面の内在的な距離から凸多面体が合同を除いて一意に定まります。平面の多角形を表裏から二重に覆う場合も含みます。また、貼り合わせた辺が完成形の面の途中を通ることもあります。

原論文では、境界上の1頂点を選び、そこで出会う2本の辺を端から合わせる操作（*zipping*）を繰り返して、辺と辺の貼り合わせ方を列挙しています。辺を1本ずつ対にして閉じると、できる形は次の5種類です。左右反転を同一視すると折り線のパターンは9種です。立方体以外の8パターンには異なる鏡像があり、アプリでは右肩の *m* で表します。

| 完成形 | 原図のパターン |
| --- | --- |
| 立方体 | C0 |
| 二重に覆われた四角形 | Q0、Q1 |
| 四面体 | T0、T1 |
| 五面体 | P0、P1 |
| 八面体 | O0、O1 |

<details>
<summary>外周の14頂点の番号</summary>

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

折り線の定義では、十字形の上端の右角を1とし、外周の頂点に時計回りに番号を付けています。型紙の A–G は、そのパターンで貼り合わせる7組の辺を表します。[折り線の定義](web/geometry/patterns.js)

</details>

## 展開図を設計する

**完成形から探す** を開き、作りたい立体や平らな四角形にチェックを入れて **検索する** を押します。選んだ形ごとに原図・鏡像から1つずつ選び、組み付け済みヒンジで一体印刷できる最小の一辺を20〜300 mmの範囲で0.1 mm刻みで探します。同じ一辺ならパネル数、次いでヒンジ数の少ない組み合わせを優先します。**この設計を使う** で折り図と寸法を読み込めます。

1. **重ねるパターン** でカードを選ぶと、それぞれの折り線が同じ十字形に重なります。カードごとの **鏡像** をチェックすると、その図だけが左右反転します。C0は左右対称です。**完成形から探す** では、カードのチェック状態にかかわらず両向きを候補にします。例えばC・T・Qでは1 × 4 × 4の16通りです。
2. **組み立てる形** を切り替え、**組み立て** スライダーを動かして、それぞれの折り方を見比べます。**折り線を編集** では個々の線を有効・無効にしたり、外周で対になる7組の辺の記号 A–G を表示したりできます。
3. **製作寸法** の「正方形の一辺」には、現在のパターンと折り線に一体印刷ヒンジを配置できる最小値が入ります。例えば O1＋Q0 は「≥ 39.8 mm」です。パターンや折り線を変えると再計算します。手入力で別の寸法を選ぶこともできます。折り線の交点で区切られた各領域が1枚のパネルです。**最小内角**・**最小パネル面積**・**最短頂点間隔** の値を押すと、その箇所を展開図で確認できます。工作上の目安として、それぞれ15°・25 mm²・3.2 mmを下回ると注意が表示されます。
4. **3D ビュー** で組み立てキットを選び、**印刷配置** と **完成形** を切り替えます。印刷配置は3MFと同じ向きです。完成形では実寸の部品を折り上げて表示し、**組み立てる形** で同じシートから作れる形を選べます。一体印刷ヒンジ・磁石・スナップでは **試験片** も選べます。
5. 展開図の隣の **詳細設定** で一体印刷ヒンジを調整できます。軸の横のすき間で回転方向のはめ合いを、受けの両端のすき間で軸方向の遊びを調整します。軸の下に余裕を足すと、橋渡し部分の垂れを逃がせます。パネル同士の間隔も変更できます。試験片・本体・最小寸法の探索に同じ設定が反映されます。
6. **共有** で折り線・寸法・表示中の印刷形態・ヒンジの設定を含むリンクをコピーできます。**書き出す** を押すと、ブラウザ内で製作用ファイルを生成します。

![八面体の組み立てと、複数の折りパターンを重ねた展開図](images/studio-ja.webp)

## 実物を作る

| 出力 | 作り方 |
| --- | --- |
| 紙の展開図（PDF） | A4またはLetterに原寸（100%）で印刷します。大きい型紙は複数枚に分かれます。基準尺を測り、位置合わせの印を重ねて貼り、外周を切って破線で折ります。複数のパターンを重ねた場合は、共通の型紙に続いて、完成形ごとの折り線と貼り合わせる辺を示すページが付きます。 |
| 完成模型（STL・3MF） | 折り線と貼り合わせた辺に浅い溝が入った状態で、組み立てた形を印刷できます。平面に重なるQ系は表裏の模様が見える厚さ2.4 mmの模型になります。 |
| 一体印刷ヒンジ式キット | 平らな十字形を、軸がヒンジに通った状態で一度に印刷します。スライサーでは部品の配置を保ち、サポートをオフにします。3枚組の試験片の中央を持ち、両側の標準ヒンジと短型ヒンジを1つずつ動かして確かめます。外周は折り上げてからテープで留めます。 |
| テープヒンジ式キット | 厚さ1.2 mmのパネルを平らに印刷し、型紙の上に並べます。ヒンジになるすき間を薄いテープでつなぎます。 |
| 磁石ブリッジ式キット | 印刷したパネルのくぼみに円板磁石を入れ、布に磁石を縫い込んだブリッジでつなぎます。ブリッジを取り外して外周を開くと折り替えられます。 |
| スナップリンク式キット | ボタン付きのパネルを硬質フィラメントで、リンクを柔らかいTPUで印刷します。配置図の指示に従ってリンクをボタンにはめます。 |

**書き出す → 組み立てキット** で方式と形式を選べます。3MFは、すべての部品を原寸で平置きし、正方形の造形台に収まる最小の向きに回転した状態で開きます。ZIPにはSTL、原寸型紙、日英の製作手順が入ります。磁石式・スナップ式には配置図も付きます。一体印刷・磁石・スナップの各方式は、試験片だけをZIPまたは3MFで保存できます。組み立てる順序はアプリの **製作ガイド** にも掲載しています。

軸を支えなしで橋渡しする距離は標準ヒンジで3.4 mm、短型で2.6 mmです。どちらも直径2 mmの軸の下に約0.73 mmのすき間を設けています。5形の最小モデルでは15か所の鋭いパネル先端を幅0.8 mmの平らな面にしました。

O1＋Q0・一辺60 mmの一体印刷モデルは、生成を待たずに直接保存できます。[ヒンジ試験片（3MF）](https://shizuo-kaji.github.io/AlexandrovPuzzle/models/hinge-sample.3mf) · [本体（3MF）](https://shizuo-kaji.github.io/AlexandrovPuzzle/models/O1-Q0-hinged-60mm.3mf) · [型紙・手順付きキット（ZIP）](https://shizuo-kaji.github.io/AlexandrovPuzzle/models/O1-Q0-hinged-60mm.zip)

**5形すべてに折れる最小モデルは C0＋T0＋Q0＋P0＋O0、一辺72.1 mmです。** 鏡像を含む256通りから選んだ30枚・37ヒンジのシートです。3MFは造形台の上で約41.43°回転した向きで開き、外寸は約239.60 × 239.60 × 7.65 mmです。[本体（3MF）](https://shizuo-kaji.github.io/AlexandrovPuzzle/models/C0-T0-Q0-P0-O0-hinged-72.1mm.3mf) · [型紙・手順付きキット（ZIP）](https://shizuo-kaji.github.io/AlexandrovPuzzle/models/C0-T0-Q0-P0-O0-hinged-72.1mm.zip)

3枚組の試験片は本体と同じ軸の高さで印刷できます。[5形モデル用（3MF）](https://shizuo-kaji.github.io/AlexandrovPuzzle/models/hinge-sample.3mf) · [C0＋T1＋P0＋O0用（3MF）](https://shizuo-kaji.github.io/AlexandrovPuzzle/models/hinge-sample-low.3mf)

一辺を150 mmにすると、C0＋T0＋Q0＋P1＋O1の5形を、37枚のパネルと50個の組み付け済みヒンジで一体印刷できます。3MFは約44.07°回転した配置で、外寸は516.72 × 516.72 × 7.65 mmです。STLを十字形の向きで置いたときの実寸は443.8 × 593.8 mmです。[本体（3MF）](https://shizuo-kaji.github.io/AlexandrovPuzzle/models/C0-T0-Q0-P1-O1-hinged-150mm.3mf) · [分割型紙・手順付きキット（ZIP）](https://shizuo-kaji.github.io/AlexandrovPuzzle/models/C0-T0-Q0-P1-O1-hinged-150mm.zip)

| 一辺60 mmの重ね図 | 確認したキット | ダウンロード |
| --- | --- | --- |
| C0＋T0＋Q0＋P1＋O1（5形） | テープ式・37枚。内側の50区間のうち14か所は、一体印刷用の短いヒンジを置くにも取り付け幅が足りません。 | [3MF](https://shizuo-kaji.github.io/AlexandrovPuzzle/models/C0-T0-Q0-P1-O1-tape-60mm.3mf) · [型紙付きZIP](https://shizuo-kaji.github.io/AlexandrovPuzzle/models/C0-T0-Q0-P1-O1-tape-60mm.zip) |
| C0＋Q0＋P1＋O1（4形） | 一体印刷・22枚・26ヒンジ。4形それぞれについて、折り始めから完成まで1%刻みでパネル間の貫通を検査しました。 | [3MF](https://shizuo-kaji.github.io/AlexandrovPuzzle/models/C0-Q0-P1-O1-hinged-60mm.3mf) · [型紙付きZIP](https://shizuo-kaji.github.io/AlexandrovPuzzle/models/C0-Q0-P1-O1-hinged-60mm.zip) |

<img src="images/image1.jpg" height="150" alt="ヒンジ付きの試作模型を開いた状態と折った状態"> <img src="images/image2.jpg" height="150" alt="異なる形に組み立てた3Dプリントの試作模型">

## ローカルで起動する

Node.js 22以降を用意し、リポジトリのルートで開発サーバーを起動します。

```sh
npm run dev
```

ブラウザでスタジオを開き、画面上部の **日本語** または **EN** で表示言語を選びます。[ローカルのスタジオ](http://127.0.0.1:4173/)

`npm test` で折り方の幾何、印刷用メッシュ、書き出しを検証できます。`npm run build` を実行すると、公開用の静的ファイルが `dist/` に生成されます。


## 参考文献

- 竹永耕大・梶静雄「Alexandrov Puzzle」*Proceedings of Bridges 2022*, pp. 371–374. [論文・補足資料](https://archive.bridgesmathart.org/2022/bridges2022-371.html)
- A. D. Alexandrov. *Convex Polyhedra*. Springer Monographs in Mathematics, 2005. [書籍](https://doi.org/10.1007/b137434)
- Anna Lubiw、Joseph O’Rourke. “When Can a Polygon Fold to a Polytope?” Smith College Technical Report 048, 1996. 同年、米国ニュージャージー州ローレンスビルのAMS会議で発表。[著者による文献一覧](https://www.science.smith.edu/~jorourke/papers.php)
- Erik Demaine、Martin Demaine、Anna Lubiw、Joseph O’Rourke、Irena Pashchenko. “Metamorphosis of the Cube.” *SoCG ’99*, pp. 409–410. [論文・動画](https://erikdemaine.org/papers/SoCG99v/)
- Erik D. Demaine、Joseph O’Rourke. *Geometric Folding Algorithms: Linkages, Origami, Polyhedra*. Cambridge University Press, 2007. [書籍・補足資料](https://www.gfalop.org/)
- Daniel Kane、Gregory N. Price、Erik D. Demaine. “A Pseudopolynomial Algorithm for Alexandrov’s Theorem.” *WADS 2009*, Lecture Notes in Computer Science 5664, pp. 435–446. [論文](https://erikdemaine.org/papers/Alexandrov_WADS2009/)
