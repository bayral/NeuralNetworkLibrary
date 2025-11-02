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
    public class NeuralNetwork2Layers
    {
        public delegate void Progress(int percent, string message);
        public Progress? TrainProgress;

        public mnMatrix[] W { get; private set; }   // Poids (Weights)
        public mnMatrix[] b { get; private set; } // Biais (Bias)  (1, 1)

        ///<summary>
        /// initialisation du réseau de neurones à 2 couches
        /// n0 = inputSize, n1 = hiddenSize, n2 = outputSize
        ///</summary>
        public NeuralNetwork2Layers(int inputSize, int hiddenSize, int outputSize)
        {
            W = new mnMatrix[2];
            b = new mnMatrix[2];

            // Initialisation des poids W et du biais b
            W[0] = mnMatrix.Build.Random(hiddenSize, inputSize);
            // b: Biais (scalaire, car nous avons une seule sortie)
            b[0] = mnMatrix.Build.Random(hiddenSize, 1);
            // Initialisation des poids W et du biais b
            W[1] = mnMatrix.Build.Random(outputSize, hiddenSize);
            // b: Biais (scalaire, car nous avons une seule sortie)
            b[1] = mnMatrix.Build.Random(outputSize, 1);

        }

        /// <summary>
        /// fonction d'activation sigmoïde
        /// </summary>
        /// <param name="Z"> matrice Z</param>
        /// <returns></returns>
        private mnMatrix Sigmoid(mnMatrix Z)
        {
            return Z.Map(z => 1.0 / (1.0 + Math.Exp(-z)));
        }

        /// <summary>
        /// Effectue la propagation avant et retourne toutes les activations A et toutes les valeurs Z.
        /// Renvoie un tuple (A, cache_Z) où A est un tableau des activations de chaque couche et cache_Z est un tableau des valeurs Z de chaque couche.
        /// <param name="X"/>: La matrice d'entrée.</param>
        /// </summary>
        public (mnMatrix[] A, mnMatrix[] cache_Z) Forward_propagation(mnMatrix X)
        {
            mnMatrix[] cA = new mnMatrix[2];
            mnMatrix[] cZ = new mnMatrix[2];

            // L'entrée de la première couche est X
            mnMatrix A_prev = X;
            for (int layer = 0; layer < 2; layer++)
            {
                // Calcul de Z
                mnMatrix Z = W[layer].Multiply(A_prev);

                // Ajout du Biais (Broadcasting Manuel)
                mnMatrix Zb = Z.Clone(); // Créer une copie modifiable de Z

                // On extrait la colonne unique de b[layer] comme un Vector<double>.
                mnVector biasVector = b[layer].Column(0);

                // On boucle sur toutes les colonnes de Z et on ajoute le biais à chacune.
                for (int j = 0; j < Zb.ColumnCount; j++)
                {
                    mnVector currentColumn = Zb.Column(j);
                    mnVector newColumn = currentColumn.Add(biasVector);
                    Zb.SetColumn(j, newColumn); // Met à jour la colonne dans la matrice Zb
                }

                // Application de la fonction d'activation sigmoïde
                cA[layer] = Sigmoid(Zb);
                cZ[layer] = Zb;

                // Pour la prochaine couche, X devient A[layer]
                A_prev = cA[layer];
            }

            return (cA, cZ);
        }

        /// <summary>
        /// Fonction de perte (Log Loss / Cross-Entropy Binaire)
        /// </summary>
        public double LogLoss(mnMatrix A, mnMatrix y)
        {
            int m = y.ColumnCount;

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


        /// <summary>
        /// Dérivée de la Sigmoïde par rapport à Z: sigma'(Z) = sigma(Z) * (1 - sigma(Z)).
        /// Nécessite la fonction Sigmoid(Z).
        /// </summary>
        private mnMatrix SigmoidDerivativeFromZ(mnMatrix Z)
        {
            // A = sigma(Z)
            mnMatrix A = Sigmoid(Z);

            // 1 - A
            mnMatrix OneMinusA = mnMatrix.Build.Dense(A.RowCount, A.ColumnCount, 1.0).Subtract(A);

            // A * (1 - A) (multiplication élément par élément)
            return A.PointwiseMultiply(OneMinusA);
        }

        /// <summary>
        /// fonction de calcul des gradients par rétropropagation
        /// </summary>
        /// <param name="A"> matrice des Activations</param>
        /// <param name="X"> matrice X</param>
        /// <param name="y">< matrice y/param>
        /// <param name="Z_cache"> matrice Z prcalculées</param>
        /// <returns></returns>
        // --- Calcul des Gradients ---
        // Équivalent de def gradients(A, X, y):
        // Renvoie un tuple (dW, db)
        public (mnMatrix[] dW, mnMatrix[] db) Back_propagation(mnMatrix[] A, mnMatrix X, mnMatrix y, mnMatrix[] Z_cache)
        {
            // Le nombre de couches entraînables (2 dans ce cas)
            int num_layers = W.Length;
            // Le nombre d'exemples (m) est le nombre de colonnes après transposition
            int m = y.ColumnCount;
            double m_inv = 1.0 / m;

            // Tableaux pour stocker les gradients (taille 2)
            mnMatrix[] dW = new mnMatrix[num_layers];
            mnMatrix[] db = new mnMatrix[num_layers];

            // Initialisation de dZ pour la couche de sortie (L=2) : dZ[2] = A[2] - y
            mnMatrix lastA = A[num_layers - 1]; // Dernière activation A[2]
            mnMatrix dZ = lastA.Subtract(y); // dZ représente dZ[l] à chaque étape

            // Boucle sur les couches en sens inverse : de l'indice 1 (Couche 2) à l'indice 0 (Couche 1)
            for (int l_index = num_layers - 1; l_index >= 0; l_index--)
            {
                // 1. dZ = A - y
                // on utilissera le Z-cache, puisque les valeurs ont déjà été calculées.
                // mnMatrix dZ = A.Subtract(y);

                // Détermination de l'activation précédente A[l-1]
                // Si l_index = 0, A_prev = X (A[0]). Sinon, A_prev = A[l_index - 1].
                mnMatrix A_prev = (l_index == 0)
                    ? X
                    : A[l_index - 1];

                // 2. dW = 1 / len(y) * np.dot(X.T, dZ)
                // dW est la dérivée de la perte par rapport aux poids.
                // dW[l] = 1/m * dZ[l] * A[l-1].T
                dW[l_index] = dZ.Multiply(A_prev.Transpose()).Multiply(m_inv);

                // db[l] = 1/m * np.sum(dZ[l], axis=1, keepdims=True)
                db[l_index] = dZ.RowSums().ToColumnMatrix().Multiply(m_inv);

                // 3. Propagation de l'erreur vers la couche précédente (dZ[l-1])
                if (l_index > 0)
                {
                    // W[l] est le poids de la couche actuelle
                    // Propagation de l'erreur : W[l].T * dZ[l]
                    mnMatrix ErrorPropagation = W[l_index].Transpose().Multiply(dZ);

                    // Dérivée de la Sigmoïde : g'(Z[l-1]) = SigmoidDerivativeFromZ(Z[l-1])
                    mnMatrix Z_prev_cache = Z_cache[l_index - 1];
                    mnMatrix SigmoidPrime = SigmoidDerivativeFromZ(Z_prev_cache);

                    // Mise à jour de dZ pour la prochaine itération : dZ[l-1]
                    dZ = ErrorPropagation.PointwiseMultiply(SigmoidPrime);
                }

            }
            return (dW, db);
        }

       
        /// <summary>
        /// --- Mise à jour des paramètres ---
        /// Équivalent de def update(dw, db, learning_rate)
        /// </summary>
        /// <param name="dW"></param>
        /// <param name="db"></param>
        /// <param name="learningRate"></param>
        public void UpdateParameters(mnMatrix[] dW, mnMatrix[] db, double learningRate)
        {
            int num_layers = W.Length;
            for (int l_index = 0; l_index < num_layers; l_index++)
            {
                // W = W - learning_rate * dW
                W[l_index] = W[l_index].Subtract(dW[l_index].Multiply(learningRate));

                // b[l] = b[l] - learning_rate * db[l]
                b[l_index] = b[l_index].Subtract(db[l_index].Multiply(learningRate));
            }

        }

        /// <summary>
        /// --- Entraînement du modèle ---
        /// </summary>
        /// <param name="X"> matrice X</param>
        /// <param name="y"> matrice y</param>
        /// <param name="learningRate"> seuil d'apprentissage</param>
        /// <param name="n_iter"> Nombre d'iteration</param>
        /// <returns></returns>
        public (List<double> lossHistory, List<double> accuracyHistory) Train(mnMatrix X, mnMatrix y, double learningRate = 0.1, int n_iter = 100)
        {
            List<double> lossHistory = [];
            List<double> accuracyHistory = [];

            for (int i = 0; i < n_iter; i++)
            {
                (mnMatrix[] Activations, mnMatrix[] Z_cache) = Forward_propagation(X);

                // Calcul et mise à jour des gradients
                (mnMatrix[] dW, mnMatrix[] db) = Back_propagation(Activations, X, y, Z_cache);

                // Mise à jour des paramètres (W et b de la classe)
                UpdateParameters(dW, db, learningRate);

                // Calcul des métriques toutes les N itérations
                if (i % (n_iter / 10) == 0 || i == n_iter - 1)
                {
                    //  ---Calcul et stockage de la perte ---
                    var LastActivation = Activations[Activations.Length - 1];
                    double currentLoss = LogLoss(LastActivation, y);
                    lossHistory.Add(currentLoss);

                    // --- Calcul de la Précision ---
                    // Appel de Predict pour obtenir les prédictions binaires (sur X)
                    (mnMatrix predictions, _) = Predict(X, 0.5);

                    // 3. Calcul de l'accuracy, en comparant la matrice (m, 1) prédite
                    // avec la matrice y originale (m, 1)
                    double currentAccuracy = Utility.CalculateAccuracyColumns(predictions, y);
                    accuracyHistory.Add(currentAccuracy);
                    // affichage périodique
                    if (TrainProgress != null)
                    {
                        int percent = (int)((i + 1) * 100.0 / n_iter);
                        string message = $"Épocs {i + 1}/{n_iter} | Perte: {currentLoss:F5} | Précision: {currentAccuracy:P2}";
                        TrainProgress(percent, message);
                    }
                }
            }

            return (lossHistory, accuracyHistory) ; // Retourne l'historique de la perte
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
            (mnMatrix[] A, _) = Forward_propagation(X_test); // C'est le niveau de confiance (probabilité que ce soit la classe 1)
          
            // 2. Prédiction binaire
            var lastA = A[A.Length - 1];
            mnMatrix predictions = lastA.Map(a => a >= threshold ? 1.0 : 0.0);

            // Retourne les deux matrices
            return (predictions, lastA);
        }

    }
}
