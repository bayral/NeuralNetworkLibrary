using MathNet.Numerics.LinearAlgebra;
using NeuralNetworkLibrary;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace NuralNetworkLibrairyTest
{
    // Utilisation des alias pour simplifier les types Math.NET
    using mnMatrix = Matrix<double>;
    using mnVector = Vector<double>;
    
    [TestClass]
    public sealed class GradientChecker
    {
        // Petite valeur pour la perturbation (epsilon)
        const double epsilon = 1e-6;

        /// <summary>
        /// Calcule le gradient numérique pour un poids ou un biais spécifique.
        /// </summary>
        public double ComputeNumericalGradient(NeuralNetworkNLayers nn, mnMatrix X, mnMatrix Y, int layerIndex, bool isWeight, int rowIndex, int colIndex)
        {
            var nn_clone = nn.Clone(); // Cloner le réseau pour éviter de modifier l'original

            // Récupérer le paramètre (W ou b)
            mnMatrix paramMatrix = isWeight ? nn_clone.W[layerIndex] : nn_clone.b[layerIndex];

            // 1. Sauvegarder la valeur originale
            double originalValue = paramMatrix[rowIndex, colIndex];

            // --- Calcul de J(θ + ε) ---
            paramMatrix[rowIndex, colIndex] = originalValue + epsilon;
            (var A_plus, _) = nn_clone.Forward_propagation(X);
            double J_plus = nn_clone.LogLoss(A_plus.Last(), Y); // A_plus.Last() car la dernière activation est A[L-1]

            // --- Calcul de J(θ - ε) ---
            paramMatrix[rowIndex, colIndex] = originalValue - epsilon;
            (var A_minus, _) = nn_clone.Forward_propagation(X);
            double J_minus = nn_clone.LogLoss(A_minus.Last(), Y);

            // --- Réinitialiser la valeur et Calculer le gradient numérique ---
            paramMatrix[rowIndex, colIndex] = originalValue;

            return (J_plus - J_minus) / (2 * epsilon);
        }

        /// <summary>
        /// Génère une matrice aléatoire de dimensions spécifiées
        /// </summary>
        private mnMatrix GenerateRandomMatrix(int rows, int cols)
        {
            return mnMatrix.Build.Random(rows, cols);
        }

        /// <summary>
        /// Génère une matrice (1, cols) de 0 ou 1
        /// </summary>  
        private mnMatrix GenerateBinaryLabels(int cols)
        {
            return mnMatrix.Build.Random(1, cols).Map(v => v > 0.5 ? 1.0 : 0.0);
        }


        [TestMethod]
        public void Backpropagation_GradientChecking_Passes()
        {
            // 1. Préparation d'un petit modèle et de données
            var dims = new List<int>() { 5, 3, 1 };
            var NN = new NeuralNetworkLibrary.NeuralNetworkNLayers(dims);

            // Données très petites (5 features, 3 échantillons)
            mnMatrix X_small = GenerateRandomMatrix(5, 3);
            mnMatrix Y_small = GenerateBinaryLabels(3);

            // 2. Calcul du Gradient Analytique (Votre méthode)
            (var A, var Z_cache) = NN.Forward_propagation(X_small);
            (var dW_analytique, var db_analytique) = NN.Back_propagation(A, X_small, Y_small, Z_cache);

            // 3. Vérification des gradients sur la première couche (W[0] et b[0])
            int l = 0; // Couche 0
            int n_rows_W = NN.W[l].RowCount;
            int n_cols_W = NN.W[l].ColumnCount;

            // --- Test sur un Poids (W[0][0, 0]) ---
            double dW_num = ComputeNumericalGradient(NN, X_small, Y_small, l, true, 0, 0);
            double dW_ana = dW_analytique[l][0, 0];
            AssertGradientSimilarity(dW_num, dW_ana);

            // --- Test sur un Biais (b[0][0, 0]) ---
            double db_num = ComputeNumericalGradient(NN, X_small, Y_small, l, false, 0, 0);
            double db_ana = db_analytique[l][0, 0];
            AssertGradientSimilarity(db_num, db_ana);
        }

        // Fonction de comparaison de la similarité des gradients
        private void AssertGradientSimilarity(double gradNum, double gradAna, double tolerance = epsilon)
        {
            // Calcul de la différence relative:
            double numerator = Math.Abs(gradNum - gradAna);
            double denominator = Math.Abs(gradNum) + Math.Abs(gradAna);

            // Pour éviter une division par zéro si les gradients sont nuls
            double difference = denominator == 0 ? 0.0 : numerator / denominator;

            // Si la différence est supérieure à 1e-7, le gradient est incorrect
            Assert.IsTrue(difference < tolerance, $"Gradient Incohérent: Différence {difference:E2}");
        }
    }
}
