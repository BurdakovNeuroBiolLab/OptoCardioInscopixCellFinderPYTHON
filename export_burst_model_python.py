#!/usr/bin/env python
"""
export_burst_model_python.py: write ECGBurstModel_python.mat from ECGBurstModel.mat
without MATLAB.

ECGBurstModel.mat (OptoCardioInscopixAnalysisExtractCellsAndHeartRateMATLAB) holds the
ECG burst model as a MATLAB TreeBagger object, which scipy cannot read. The mat-io
package decodes MATLAB objects, so this script takes the 500 trees out of it (split
variable, cut point, children and class probabilities of every node) and saves them as
plain arrays in ECGBurstModel_python.mat, the same layout as
export_burst_model_for_python.m writes in MATLAB. A_Parent_Align_Heka_Pupil_Inscopix.py
uses that file to label the laser trains keep / misfire / reject.

    pip install mat-io
    python export_burst_model_python.py [ECGBurstModel.mat] [ECGBurstModel_python.mat]

Without arguments it reads ECGBurstModel.mat from this folder or from the MATLAB
repository cloned next to this one, and writes ECGBurstModel_python.mat in this folder.
Run it again whenever ECGBurstModel.mat is retrained.

The MATLAB exporter also stores test inputs with MATLAB's own scores, which the Python
loader compares against; this one cannot (no MATLAB), so instead it checks that every
tree is complete and consistent (children, leaves, probabilities that match the class
counts) before saving.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MATLAB_REPOS = ("OptoCardioInscopixAnalysisExtractCellsAndHeartRateMATLAB",
                "OptoCardioInscopixAnalysisExtractCellsAndHeartRate")    # new name, old name


def _names(a):
    return [str(np.ravel(x)[0]) for x in np.ravel(a)]


def _class_order(tree, fallback):
    """Class order of a tree's ClassProb columns (its ClassSummary.ClassNames)."""
    try:
        lab = tree.properties["ClassSummary"][0, 0]["ClassNames"].properties["L"]
        names = [str(c) for c in getattr(lab, "categories", [])] or [str(np.ravel(x)[0]) for x in np.ravel(lab)]
        if len(names) == len(fallback):
            return names
    except Exception:  # noqa: BLE001 - use the forest's order
        pass
    return list(fallback)


def find_model():
    for c in [os.path.join(HERE, "ECGBurstModel.mat")] + [
            os.path.join(os.path.dirname(HERE), r, "ECGBurstModel.mat") for r in MATLAB_REPOS]:
        if os.path.isfile(c):
            return c
    raise FileNotFoundError("ECGBurstModel.mat not found here or in ../" + MATLAB_REPOS[0]
                            + "; give its path as the first argument.")


def export(src, dst):
    try:
        from matio import load_from_mat
    except ImportError:
        sys.exit("Needs the mat-io package:  pip install mat-io")
    import scipy.io as sio

    print(f"Reading {src}")
    m = load_from_mat(src)["model"][0, 0]
    rf = m["rf"]
    if getattr(rf, "classname", "") != "CompactTreeBagger":
        raise ValueError(f"model.rf is a {getattr(rf, 'classname', type(rf))}, not a CompactTreeBagger")
    P = rf.properties
    features = _names(m["features"])
    class_names = _names(P["ClassNames"])
    trees = P["Trees"].ravel()
    n_feat = len(features)

    cut_var, cut_point, children, class_prob, tree_classes = [], [], [], [], []
    for k, tree in enumerate(trees):
        I = tree.properties["Impl"].properties
        cv = np.asarray(I["CutVar"], float).ravel()
        cp = np.asarray(I["CutPoint"], float).ravel()
        ch = np.asarray(I["Children"], float)
        pr = np.asarray(I["ClassProb"], float)
        cnt = np.asarray(I["ClassCount"], float)
        branch = np.asarray(I["IsBranch"]).ravel().astype(bool)
        n = cv.size
        problems = []
        if ch.shape != (n, 2) or pr.shape != (n, len(class_names)) or cp.size != n:
            problems.append("array sizes")
        if not np.array_equal(cv > 0, branch) or cv.max() > n_feat:
            problems.append("split variables")
        if np.any(ch[~branch] != 0) or np.any(ch[branch] < 2) or np.any(ch[branch] > n):
            problems.append("children")
        if not np.allclose(pr.sum(1), 1):
            problems.append("class probabilities")
        if np.isnan(cp[branch]).any():
            problems.append("cut points")
        if np.size(I.get("SurrCutVar", [])):
            problems.append("surrogate splits (not supported)")
        if any(not (type(x).__name__ == "MatlabCanonicalEmpty" or np.size(x) == 0)
               for x in np.ravel(I["CutCategories"])):
            problems.append("categorical splits (not supported)")
        # ClassProb is what predict uses; in TreeBagger trees it equals each node's class
        # proportions in that tree's bootstrap sample (ClassCount): check the decoding
        with np.errstate(invalid="ignore", divide="ignore"):
            prop = cnt / cnt.sum(1, keepdims=True)
        ok_rows = cnt.sum(1) > 0
        if cnt.shape != pr.shape or not np.allclose(prop[ok_rows], pr[ok_rows], atol=1e-9):
            problems.append("probabilities vs class counts")
        if problems:
            raise ValueError(f"tree {k + 1}: unexpected " + ", ".join(problems))
        cut_var.append(cv)
        cut_point.append(np.where(branch, cp, 0.0))
        children.append(ch)
        class_prob.append(pr)
        tree_classes.append(np.array(_class_order(tree, class_names), dtype=object))

    obj = lambda L: np.array(list(L) + [None], dtype=object)[:-1]  # noqa: E731 -> cell array
    nt = m["noiseThr"][0, 0]
    py_model = {
        "nTrees": float(len(trees)),
        "treeCutVar": obj(cut_var), "treeCutPoint": obj(cut_point), "treeChildren": obj(children),
        "treeClassProb": obj(class_prob), "treeClassNames": obj(tree_classes),
        "classNames": np.array(class_names, dtype=object),
        "features": np.array(features, dtype=object),
        "noiseThr": {f: float(np.ravel(nt[f])[0]) for f in nt.dtype.names},
        "reviewBelow": float(np.ravel(m["reviewBelow"])[0]),
        "minKeep": float(np.ravel(m["minKeep"])[0]),
        "minMisfire": float(np.ravel(m["minMisfire"])[0]),
        "source": os.path.basename(src),
        "exportedBy": "export_burst_model_python.py",
    }
    sio.savemat(dst, {"pyModel": py_model}, do_compression=True, oned_as="column")
    n_nodes = sum(c.size for c in cut_var)
    print(f"Saved {dst}: {len(trees)} trees, {n_nodes} nodes, {n_feat} features, classes "
          f"{class_names}; every tree checked")
    return dst


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else find_model()
    dst = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "ECGBurstModel_python.mat")
    export(src, dst)
    sys.path.insert(0, HERE)
    from ecg_burst_model import load_burst_model
    load_burst_model(dst)
    print("ECGBurstModel_python.mat loads; A_Parent_Align_Heka_Pupil_Inscopix.py will use it.")


if __name__ == "__main__":
    main()
