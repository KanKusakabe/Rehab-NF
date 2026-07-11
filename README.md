# Rehab-NF

リハビリ動作（[KIMORE](https://vrai.dii.univpm.it/content/kimore-dataset) — 78人・Kinect骨格・低背部痛の運動＋臨床群ラベル）を
**条件付き Normalizing Flow** で学習し、「正常動作の密度」からのサプライズで運動障害を確率的に扱う探索。

**▶ 結果ページ（GitHub Pages）**: https://kankusakabe.github.io/Rehab-NF/

## バリエーション（同じデータで3つの使い方）
- **V1 正常動作の密度**: `p(運動特徴 | 種目)` を健常者で学習。関節角の ROM・ばらつき・滑らかさの正常分布を Flow が捉える（held-out NLL で Flow がガウス系に勝つ）。
- **V2 サプライズ = 運動障害の検出（本命）**: 健常で学んだ密度の `SURPRISE = −log p` が、独立な臨床群ラベルと整合するか。**運動麻痺(脳卒中)は検出でき、キネマティクスに出ない腰痛は検出しない**という臨床的に筋の通った妥当性を、患者データを一切使わず（教師なし）に示す。
- **V3 反実生成 = コーチング**: 患者の動作に対し、同じ種目の「健常な手本」を生成して重ね、正常域を外れた関節を具体的に指す。検出と手本生成を一つのモデルで。

各ページに **データ / 学習方法 / 結果 / 図の見方 / 解釈と使い道** を掲載。

## データについて
KIMORE の前処理済みスケルトン（NTU `.skeleton` 形式、25関節×3D）を使用。ファイル名 `G(群)S(被験者)E(種目)R(反復)` の**群コードが臨床ラベル**：`G001/G002=健常`（Expert/NotExpert・44人）、`G003/G004/G005=患者`（腰痛/パーキンソン/脳卒中・34人）。位置・向きに不変な**関節角特徴**（ROM・std・角速度std・動作時間）を使うため個人体格に頑健。

## 再現
```bash
# KIMORE の前処理済みスケルトンを展開し KIMORE_DATA に指す（.skeleton 群）
KIMORE_DATA=/path/to/skeleton python build.py   # 学習→図→docs/（Pages）生成
```
共有基盤 `nfcommon/`（zuko NSF + 埋め込みエンコーダ + 指標 + 日本語Pages生成）を使用。

_NF×人間データ探索シリーズ。姉妹: GeoLife-NF / ExtraSensory-NF / PMData-NF。_
