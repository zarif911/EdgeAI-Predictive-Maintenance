import pandas as pd
import numpy as np

from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report

from micromlgen import port

import pickle


# ============================================================
# CONFIGURATION
# ============================================================

WINDOW_SIZE = 50


# ============================================================
# FEATURE EXTRACTION
# ============================================================

def extract_features(raw_df):

    feature_rows = []

    step = WINDOW_SIZE // 2

    for i in range(
        0,
        len(raw_df) - WINDOW_SIZE,
        step
    ):

        window = raw_df.iloc[
            i:i + WINDOW_SIZE
        ]

        # ----------------------------------------------------
        # ACCELERATION MAGNITUDE
        # ----------------------------------------------------

        mags = np.sqrt(
            window['ax'] ** 2 +
            window['ay'] ** 2 +
            window['az'] ** 2
        )


        # ----------------------------------------------------
        # ACCELERATION FEATURES
        # ----------------------------------------------------

        f_acc_mean_mag = mags.mean()

        f_acc_max_peak = mags.max()

        f_acc_std_x = window['ax'].std()

        f_acc_std_y = window['ay'].std()

        f_acc_std_z = window['az'].std()


        # ----------------------------------------------------
        # AUDIO FEATURES
        # ----------------------------------------------------

        f_aud_mean = (
            window['audio_rms'].mean()
        )

        f_aud_std = (
            window['audio_rms'].std()
        )


        # ----------------------------------------------------
        # STORE FEATURES
        # ----------------------------------------------------

        feature_rows.append([

            f_acc_mean_mag,

            f_acc_max_peak,

            f_acc_std_x,

            f_acc_std_y,

            f_acc_std_z,

            f_aud_mean,

            f_aud_std

        ])


    return pd.DataFrame(
        feature_rows,
        columns=[
            'acc_mag',
            'acc_peak',
            'std_x',
            'std_y',
            'std_z',
            'aud_mean',
            'aud_std'
        ]
    )


# ============================================================
# MAIN
# ============================================================

if __name__ == '__main__':

    print()
    print("==============================================")
    print(" ADVANCED MULTIMODAL MOTOR HEALTH SVM")
    print("==============================================")
    print()


    # ========================================================
    # 1. LOAD RAW DATA
    # ========================================================

    print("[1] Loading raw datasets...")

    normal = pd.read_csv(
        'normal_data.csv'
    )

    unbalanced = pd.read_csv(
        'unbalanced_data.csv'
    )

    stalled = pd.read_csv(
        'stalled_data.csv'
    )


    print(
        "    NORMAL samples:",
        len(normal)
    )

    print(
        "    UNBALANCED samples:",
        len(unbalanced)
    )

    print(
        "    STALLED samples:",
        len(stalled)
    )


    # ========================================================
    # 2. EXTRACT WINDOW FEATURES
    # ========================================================

    print()
    print(
        "[2] Extracting statistical window features..."
    )

    print(
        "    Window size:",
        WINDOW_SIZE
    )

    print(
        "    Overlap: 50%"
    )


    feat_normal = extract_features(
        normal
    )

    feat_normal['label'] = 0


    feat_unbalanced = extract_features(
        unbalanced
    )

    feat_unbalanced['label'] = 1


    feat_stalled = extract_features(
        stalled
    )

    feat_stalled['label'] = 2


    # ========================================================
    # 3. MERGE DATASETS
    # ========================================================

    df = pd.concat(
        [
            feat_normal,
            feat_unbalanced,
            feat_stalled
        ],
        ignore_index=True
    )


    print()
    print(
        "[3] Windowed dataset created."
    )

    print(
        "    Total windows:",
        len(df)
    )


    print()
    print("    Class distribution:")

    print(
        df['label'].value_counts()
    )


    # ========================================================
    # 4. CREATE X AND Y
    # ========================================================

    feature_columns = [

        'acc_mag',

        'acc_peak',

        'std_x',

        'std_y',

        'std_z',

        'aud_mean',

        'aud_std'

    ]


    X = df[
        feature_columns
    ].values

    y = df[
        'label'
    ].values


    # ========================================================
    # 5. TRAIN / TEST SPLIT
    # ========================================================

    print()
    print(
        "[4] Splitting dataset..."
    )


    X_train, X_test, y_train, y_test = train_test_split(

        X,

        y,

        test_size=0.20,

        random_state=42,

        stratify=y

    )


    # ========================================================
    # 6. STANDARD SCALING
    # ========================================================

    print()
    print(
        "[5] Applying StandardScaler..."
    )


    scaler = StandardScaler()


    X_train_scaled = scaler.fit_transform(
        X_train
    )


    X_test_scaled = scaler.transform(
        X_test
    )


    # ========================================================
    # SAVE SCALER PARAMETERS
    # ========================================================

    scaler_params = {

        'mean': scaler.mean_,

        'scale': scaler.scale_

    }


    with open(
        'scaler_params.pkl',
        'wb'
    ) as f:

        pickle.dump(
            scaler_params,
            f
        )


    print(
        "[+] scaler_params.pkl saved"
    )


    # ========================================================
    # 7. GRID SEARCH
    # ========================================================

    print()
    print(
        "[6] Searching for best SVM parameters..."
    )

    print()


    param_grid = {

        'C': [
            0.1,
            1,
            10,
            100
        ],

        'gamma': [
            'scale',
            1,
            0.1,
            0.001
        ],

        'kernel': [
            'rbf'
        ]

    }


    grid = GridSearchCV(

        SVC(),

        param_grid,

        refit=True,

        verbose=2,

        n_jobs=-1

    )


    grid.fit(
        X_train_scaled,
        y_train
    )


    # ========================================================
    # 8. DISPLAY BEST PARAMETERS
    # ========================================================

    print()
    print(
        "=============================================="
    )

    print(
        "[+] BEST SVM PARAMETERS"
    )

    print(
        "=============================================="
    )

    print(
        grid.best_params_
    )


    # ========================================================
    # 9. EVALUATE BEST MODEL
    # ========================================================

    best_model = grid.best_estimator_


    predictions = best_model.predict(
        X_test_scaled
    )


    print()
    print(
        "=== Advanced 7-Feature SVM Classification Report ==="
    )


    print(
        classification_report(

            y_test,

            predictions,

            target_names=[
                'NORMAL',
                'UNBALANCED',
                'STALLED'
            ]

        )
    )


    # ========================================================
    # 10. FIX MICROMLGEN GAMMA PROBLEM
    # ========================================================

    print()
    print(
        "[7] Preparing model for micromlgen..."
    )


    print(
        "    Original gamma:",
        best_model.gamma
    )


    print(
        "    Internal gamma:",
        best_model._gamma
    )


    # --------------------------------------------------------
    # IMPORTANT
    #
    # If sklearn selected:
    #
    # gamma = 'scale'
    #
    # sklearn internally calculates the actual numeric
    # gamma and stores it in:
    #
    # best_model._gamma
    #
    # micromlgen requires:
    #
    # best_model.gamma
    #
    # to be an actual float.
    #
    # Therefore we replace the public gamma value with
    # the already-calculated internal gamma.
    # --------------------------------------------------------

    best_model.gamma = float(
        best_model._gamma
    )


    print(
        "    Fixed gamma:",
        best_model.gamma
    )


    print(
        "    Gamma type:",
        type(best_model.gamma)
    )


    # ========================================================
    # 11. EXPORT MODEL.H
    # ========================================================

    print()
    print(
        "[8] Generating model.h..."
    )


    cpp_code = port(

        best_model,

        class_map={

            0: 'NORMAL',

            1: 'UNBALANCED',

            2: 'STALLED'

        }

    )


    with open(
        'model.h',
        'w'
    ) as f:

        f.write(
            cpp_code
        )


    print(
        "[+] SUCCESS: model.h generated!"
    )


    # ========================================================
    # 12. GENERATE SCALER CONFIG
    # ========================================================

    print()
    print(
        "[9] Generating scaler_config.h..."
    )


    with open(
        'scaler_config.h',
        'w'
    ) as f:

        f.write(
            "// ==========================================\n"
        )

        f.write(
            "// StandardScaler parameters\n"
        )

        f.write(
            "// Generated automatically\n"
        )

        f.write(
            "// ==========================================\n\n"
        )


        f.write(
            "#define NUM_FEATURES 7\n\n"
        )


        # MEANS

        f.write(
            "const float SCALER_MEAN[7] = {"
        )

        f.write(
            ", ".join(

                f"{x:.9f}f"

                for x in scaler.mean_

            )
        )

        f.write(
            "};\n\n"
        )


        # SCALES

        f.write(
            "const float SCALER_SCALE[7] = {"
        )

        f.write(
            ", ".join(

                f"{x:.9f}f"

                for x in scaler.scale_

            )
        )

        f.write(
            "};\n"
        )


    print(
        "[+] SUCCESS: scaler_config.h generated!"
    )


    # ========================================================
    # COMPLETE
    # ========================================================

    print()
    print(
        "=============================================="
    )

    print(
        " COMPLETE"
    )

    print(
        "=============================================="
    )

    print(
        "Generated files:"
    )

    print(
        "  1. model.h"
    )

    print(
        "  2. scaler_config.h"
    )

    print(
        "  3. scaler_params.pkl"
    )

    print()