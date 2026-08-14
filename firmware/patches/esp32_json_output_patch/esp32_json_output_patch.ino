// ============================================================
// OPTIONAL: emit one machine-readable line per inference
//
// The dashboard already parses your existing "MOTOR STATE: ..."
// block, so this patch is not required. It is worth applying if
// you want a single compact line instead of a 20-line block --
// less serial traffic, no regex, and the same line can be POSTed
// to a cloud endpoint later without changing anything.
//
// WHERE: in StepperPredictiveInferenceAdvanced.ino, section
// "9. OUTPUT". Either replace that whole block with the call
// below, or add the call just before it and keep the pretty
// print for the Arduino Serial Monitor.
// ============================================================

void publishJson(
    const char *state,
    int         prediction,
    float      *raw_features,
    uint32_t    dsp_time,
    uint32_t    scale_time,
    uint32_t    svm_time)
{
    Serial.print("{\"state\":\"");
    Serial.print(state);

    Serial.print("\",\"id\":");
    Serial.print(prediction);

    Serial.print(",\"f\":[");
    for (int i = 0; i < NUM_FEATURES; i++)
    {
        Serial.print(raw_features[i], 4);
        if (i < NUM_FEATURES - 1) Serial.print(",");
    }

    Serial.print("],\"t\":{\"dsp\":");
    Serial.print(dsp_time);

    Serial.print(",\"scale\":");
    Serial.print(scale_time);

    Serial.print(",\"svm\":");
    Serial.print(svm_time);

    Serial.println("}}");
}


// Call site, inside loop() where section 9 begins:
//
//     publishJson(state, prediction, raw_features,
//                 dsp_time, scale_time, svm_time);
//
// Note: `state` in your sketch is a String / const char*.
// If it is a String, pass state.c_str() instead.
