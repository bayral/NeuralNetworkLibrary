using MathNet.Numerics;
using MathNet.Numerics.Interpolation;
using MathNet.Numerics.LinearAlgebra;
using System;
using System.Diagnostics;
using System.Linq;


namespace NeuralNetworkLibrary
{
    // Utilisation des alias pour simplifier les types Math.NET
    using mnMatrix = Matrix<double>;
    using mnVector = Vector<double>;

    /// <summary>
    /// Classe Model pour représenter un modèle de réseau de neurones  
    /// </summary>  
    public class Perceptron
    {
        public delegate void Progress(int percent, string message);
        public Progress? TrainProgress;

        public mnMatrix W { get; private set; }   // Poids (Weights)
        public mnMatrix b { get; private set; } // Biais (Bias)  (1, 1)

        // Taille du jeu de données (nombre d'échantillons)
        private int m;
        public Perceptron(mnMatrix X)
        {
            int n_features = X.ColumnCount;
            m = X.RowCount; // Nombre d'échantillons

            // Initialisation des poids W et du biais b
            // Simplification pour un seul neurone de sortie: W est un vecteur de taille n_features
            W = mnMatrix.Build.Random(n_features, 1);
            // b: Biais (scalaire, car nous avons une seule sortie)
            b = mnMatrix.Build.Random(1, 1);
        }

        /// <summary>
        /// fonction d'activation sigmoïde
        /// </summary>
        /// <param name="Z"></param>
        /// <returns></returns>
        private mnMatrix Sigmoid(mnMatrix Z)
        {
            return Z.Map(z => 1.0 / (1.0 + Math.Exp(-z)));
        }

        public mnMatrix Model(mnMatrix X)
        {
            // Calcul de la sortie linéaire 
            mnMatrix Z = X.Multiply(W);
            Z = Z.Add(b[0, 0]);

            // Application de la fonction d'activation sigmoïde
            mnMatrix A = Sigmoid(Z); 
            return A;
        }

        /// <summary>
        /// Fonction de perte (Log Loss / Cross-Entropy Binaire)
        /// </summary>
        public double LogLoss(mnMatrix A, mnMatrix y)
        {
            int m = y.RowCount;

            // Epsilon (1e-15) ajouté pour éviter Math.Log(0)
            double epsilon = 1e-15;

            // Calcul du Terme 1: y * log(A)
            var term1 = y.PointwiseMultiply(A.Map(a => Math.Log(a + epsilon)));

            // Calcul du Terme 2: (1 - y) * log(1 - A)
            var term2 = y.Map(v => 1.0 - v).PointwiseMultiply(A.Map(a => Math.Log(1.0 - a + epsilon)));

            // La méthode Sum() doit être appelée sur le résultat de l'addition (termes 1 et 2)
            // Additionne les deux matrices (m, 1) puis additionne tous les éléments de la matrice résultante
            var lossMatrix = term1.Add(term2);
            double totalSum = lossMatrix.Enumerate().Sum();

            // Calcul final de la Log Loss
            double logloss = -(1.0 / m) * totalSum;

            return logloss;
        }

       

        // --- Calcul des Gradients ---
        // Équivalent de def gradients(A, X, y):
        // Renvoie un tuple (dW, db)
        public (mnMatrix dW, mnMatrix db) Gradients(mnMatrix A, mnMatrix X, mnMatrix y)
        {
            // 1. dZ = A - y
            mnMatrix dZ = A.Subtract(y);

            // 2. dW = 1 / len(y) * np.dot(X.T, dZ)
            // dW est la dérivée de la perte par rapport aux poids.
            // X.T * dZ est la multiplication matricielle: (n_features, m) * (m, 1) = (n_features, 1)

            mnMatrix X_T = X.Transpose();
            mnMatrix dW = X_T.Multiply(dZ); 

            // dW = dW / m
            dW = dW.Multiply(1.0 / m);

            // 3. db = 1 / len(y) * np.sum(dZ)
            // db est la dérivée de la perte par rapport au biais (scalaire)
            double db_scalar = dZ.Enumerate().Sum() * (1.0 / m);
            mnMatrix db = mnMatrix.Build.Dense(1, 1, db_scalar);

            return (dW, db);
        }

        // --- Mise à jour des paramètres ---
        // Équivalent de def update(dw, db, learning_rate):
        // Renvoie un tuple (W, b) mis à jour
        public void Update(mnMatrix dW, mnMatrix db, double learningRate)
        {
            // W = W - learning_rate * dW
            W = W - dW * learningRate;

            // b = b - learning_rate * db
            b = b - db * learningRate;
        }

       // Ajout de la méthode Train à la classe Perceptron
        public List<double> Train(mnMatrix X, mnMatrix y, double learningRate = 0.1, int n_iter = 100)
        {
            List<double> lossHistory = new List<double>();

            for (int i = 0; i < n_iter; i++)
            {
                mnMatrix A = Model(X);

                // Calcul et stockage de la perte
                double currentLoss = LogLoss(A, y);
                lossHistory.Add(currentLoss);

                // ... (affichage périodique) ...

                // Calcul et mise à jour des gradients
                (mnMatrix dW, mnMatrix db) = Gradients(A, X, y);

                // L'objet est mis à jour en place via this.W et this.b
                Update(dW, db, learningRate);
                if (TrainProgress != null)
                {
                   if (i % (n_iter / 10) == 0 || i == n_iter - 1)
                   {
                       int percent = (int)((i + 1) * 100.0 / n_iter);
                       TrainProgress(percent, $"Itération {i + 1}/{n_iter}, Perte: {currentLoss:F5}");
                    }
                }
            }

            return lossHistory; // Retourne l'historique de la perte
        }

        /// <summary>
        /// Effectue la prédiction binaire et retourne le niveau de confiance (activation sigmoïde).
        /// </summary>
        /// <param name="X_test">La matrice des données d'entrée.</param>
        /// <param name="threshold">Le seuil de classification (par défaut à 0.5).</param>
        /// <returns>Un tuple contenant la matrice des prédictions binaires et la matrice de confiance (activation).</returns>
        public (mnMatrix predictions, mnMatrix confidence) Predict(mnMatrix X_test, double threshold = 0.5)
        {
            // 1. Calcul de l'activation (A)
            mnMatrix A = Model(X_test); // C'est le niveau de confiance (probabilité que ce soit la classe 1)

            // 2. Prédiction binaire
            mnMatrix predictions = A.Map(a => a >= threshold ? 1.0 : 0.0);

            // Retourne les deux matrices
            return (predictions, A);
        }

    }
}
