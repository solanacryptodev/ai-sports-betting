use smartcore::api::{Transformer, UnsupervisedEstimator};
use smartcore::linalg::basic::matrix::DenseMatrix;
use smartcore::linear::ridge_regression::{RidgeRegression, RidgeRegressionParameters};
use smartcore::preprocessing::numerical::StandardScaler; // Required for fit/transform

pub fn run_ridge_regression_demo() -> Result<f64, Box<dyn std::error::Error>> {
    // 1. Setup Data (Load from CSV)
    // We expect a file named "data.csv" in the current directory (src-tauri)
    // The CSV should have headers. The last column is the target.
    let file_path = "data.csv";
    let mut rdr = csv::Reader::from_path(file_path)
        .map_err(|e| format!("Failed to open {}: {}", file_path, e))?;

    let mut x_raw: Vec<f64> = Vec::new();
    let mut y_train: Vec<f64> = Vec::new();
    let mut num_samples = 0;
    let mut num_features = 0;

    for result in rdr.records() {
        let record = result?;
        // Assume all columns except the last are features
        if num_features == 0 {
            num_features = record.len() - 1;
        }

        for i in 0..num_features {
            let val: f64 = record[i].parse()?;
            x_raw.push(val);
        }

        let target: f64 = record[num_features].parse()?;
        y_train.push(target);
        num_samples += 1;
    }

    println!(
        "Loaded {} samples with {} features from {}",
        num_samples, num_features, file_path
    );

    // 2. Convert to Matrix
    // Use DenseMatrix::new with row_major=true (which corresponds to the last bool argument being false? No, let's assume row_major is standard for from_row_slice)
    // smartcore 0.3.2 DenseMatrix::new(nrows, ncols, values, column_major)
    // If we have row-major data, we pass column_major=false?
    let x_matrix = DenseMatrix::new(num_samples, num_features, x_raw, false);

    // 3. SCALE THE DATA (Mandatory for Ridge)
    let scaler = StandardScaler::fit(&x_matrix, Default::default()).unwrap();
    let x_scaled = scaler.transform(&x_matrix).unwrap();

    // 4. Train Ridge Model
    // Alpha is the "Correction Strength".
    // For very small data (11 rows), a higher alpha (e.g., 1.0 to 10.0) is safer.
    // It prevents the model from overreacting to one good game.
    let ridge_params = RidgeRegressionParameters::default().with_alpha(2.0);

    let model =
        RidgeRegression::fit(&x_scaled, &y_train, ridge_params).expect("Model failed to train");

    println!("✅ Model trained using Ridge Regression (L2 Regularization)");

    // 5. Make a Prediction
    // Create a dummy next week input with 15 features
    let next_week_raw: Vec<f64> = (0..num_features).map(|j| 300.0 + j as f64).collect();

    let x_next = DenseMatrix::new(1, num_features, next_week_raw, false);

    // IMPORTANT: Scale the new data using the SAME scaler
    let x_next_scaled = scaler.transform(&x_next).unwrap();

    let pred = model.predict(&x_next_scaled).unwrap();
    println!("🔮 Predicted Points: {:.2}", pred[0]);

    Ok(pred[0])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ridge_regression() {
        let result = run_ridge_regression_demo();
        assert!(result.is_ok());
        let prediction = result.unwrap();
        println!("Test Output Prediction: {}", prediction);
        assert!(prediction > 0.0);
    }
}
