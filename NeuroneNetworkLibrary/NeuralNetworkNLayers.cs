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
    public class NeuralNetworkNLayers
    {
        public delegate void Progress(int percent, string message);
        public Progress? TrainProgress;

        public mnMatrix[] W { get; private set; }   // Poids (Weights)
        public mnMatrix[] b { get; private set; } // Biais (Bias)  (1, 1)

        public int LayersCount { get; private set; } = 0;// Nombre de couches (L)
        public List<int> Dimensions { get; private set; }  // Dimensions des couches
        public double Lambda { get; private set; } // lamba pour le l2 regularization

        private readonly WeightInitType InitType; //type d'initialisation des poids
        private readonly ActivationType HiddenActivation;
        private readonly ActivationType OutputActivation;

        private readonly IActivationFunction[] Activations; // Tableau des stratégies d'activation

        ///<summary>
        /// initialisation du réseau de neurones à N couches
        /// dimensions: [4096, 5, 5, 1] pour un réseau à 3 couches (2 cachées + 1 sortie)
        ///</summary>
        public NeuralNetworkNLayers(List<int> dimensions,
            WeightInitType initType = WeightInitType.Xavier,
            ActivationType hiddenActivation = ActivationType.ReLU, 
            ActivationType outputActivation = ActivationType.Sigmoid,
            double lambda = 10e-3) 
        {
            // Le nombre de couches (L) est déterminé par dimensions.Count - 1.
            Dimensions = dimensions;
            LayersCount = dimensions.Count - 1;
            W =  new mnMatrix[LayersCount];
            b = new mnMatrix[LayersCount];
            Activations = new IActivationFunction[LayersCount];
            HiddenActivation = hiddenActivation;
            OutputActivation = outputActivation;

            InitType = initType;
            Lambda = lambda;

            InitializeParameters(initType);
            InitializedActivationFunctions(hiddenActivation, outputActivation);
        }


        private NeuralNetworkNLayers (NeuralNetworkNLayers Model)
        {
            Dimensions = Model.Dimensions;
            LayersCount = Dimensions.Count - 1;
            Lambda = Model.Lambda;
            InitType = Model.InitType;
            HiddenActivation = Model.HiddenActivation;
            OutputActivation = Model.OutputActivation;
            Activations = new IActivationFunction[LayersCount];

            // Allouer la mémoire pour les tableaux, mais les matrices elles-mêmes sont null/non initialisées pour l'instant
            W = new mnMatrix[LayersCount];
            b = new mnMatrix[LayersCount];
        }

        private void InitializedActivationFunctions(ActivationType hiddenActivation, ActivationType outputActivation)
        {
            // Toutes les couches sauf la dernière utilisent l'activation cachée
            for (int l = 0; l < LayersCount - 1; l++)
            {
                Activations[l] = ActivationFactory.Create(hiddenActivation);
            }

            // La dernière couche (sortie) utilise l'activation de sortie
            if (LayersCount > 0)
            {
                Activations[LayersCount - 1] = ActivationFactory.Create(outputActivation);
            }
        }

        private void InitializeParameters(WeightInitType initType)
        {
            var _initializer = WeightInitializerFactory.Create(initType);

            Random rand = new Random();

            for (int l = 0; l < LayersCount; l++)
            {
                int N_prev = Dimensions[l];
                int N_current = Dimensions[l+1];

                // on recupere le limit imposé par la methode choisie
                double limit = _initializer.GetLimit(N_prev, N_current);

                // W[l] aura les dimensions N_current x N_prev (ex: W[0] = 5 x 4096)
                // W[l] est une matrice aléatoire uniforme dans [-limit, limit]
                W[l] = mnMatrix.Build.Random(N_current, N_prev).Multiply(limit * 2.0).Subtract(limit); // Multiplie par 2*limit et décale par -limit

                // b[l] aura les dimensions N_current x 1 (ex: b[0] = 5 x 1)
                // Biais initialisé à Zéro
                b[l] = mnMatrix.Build.Dense(N_current, 1, 0.0); // Le biais est généralement initialisé à zéro
            }
        }

        /// <summary>
        /// Crée une copie profonde du modèle pour les opérations de vérification de gradient.
        /// </summary>
        public NeuralNetworkNLayers Clone()
        {
            // Créer une nouvelle instance sans initialisation aléatoire
            var clone = new NeuralNetworkNLayers(this);


            // copie profonde des poids et biais
            for (int l = 0; l < this.LayersCount; l++)
            {
                // Copie des fonctions d'activation
                clone.Activations[l] = this.Activations[l];

                // Copie profonde des matrices W et b
                clone.W[l] = this.W[l].Clone(); // Utilise la méthode Clone() de Math.NET
                clone.b[l] = this.b[l].Clone();
            }

            return clone;
        }

       

        /// <summary>
        /// Effectue la propagation avant et retourne toutes les activations A et toutes les valeurs Z.
        /// Renvoie un tuple (A, cache_Z) où A est un tableau des activations de chaque couche et cache_Z est un tableau des valeurs Z de chaque couche.
        /// <param name="X"/>: La matrice d'entrée.</param>
        /// </summary>
        public (mnMatrix[] A, mnMatrix[] cache_Z) Forward_propagation(mnMatrix X)
        {
            mnMatrix[] cA = new mnMatrix[LayersCount];
            mnMatrix[] cZ = new mnMatrix[LayersCount];

            // L'entrée de la première couche est X
            mnMatrix A_prev = X;
            for (int layer = 0; layer < LayersCount; layer++)
            {
                // Calcul de Z
                mnMatrix Z = W[layer].Multiply(A_prev);

                mnMatrix B_broadcasted = mnMatrix.Build.DenseOfColumnVectors(Enumerable.Repeat(b[layer].Column(0), Z.ColumnCount));
                mnMatrix Zb = Z.Add(B_broadcasted);

                // Application de la fonction d'activation par exemple sigmoïde
                cA[layer] = Activations[layer].Activate(Zb);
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
            
            mnMatrix Ones = mnMatrix.Build.Dense(y.RowCount, y.ColumnCount, 1.0);
            mnMatrix OneMinusY = Ones.Subtract(y);
            mnMatrix OneMinusA = Ones.Subtract(A);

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

            // Calcul du terme de régularisation L2 pour la perte totale
            double l2_cost = 0;

            for (int l = 0; l < LayersCount; l++)
            {
                // Somme des carrés des poids (Frobénius)
                l2_cost += W[l].FrobeniusNorm() * W[l].FrobeniusNorm();
            }

            // Terme de régularisation L2 : (Lambda / 2m) * somme(W^2)
            l2_cost = l2_cost * Lambda / (2.0 * m);

            // Perte finale = LogLoss + L2 Cost
            double final_loss = logloss + l2_cost;

            return final_loss;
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
            // Le nombre d'exemples (m) est le nombre de colonnes après transposition
            int m = y.ColumnCount;
            double m_inv = 1.0 / m;

            // Tableaux pour stocker les gradients (taille 2)
            mnMatrix[] dW = new mnMatrix[LayersCount];
            mnMatrix[] db = new mnMatrix[LayersCount];

            // Initialisation de dZ pour la couche de sortie (L=2) : dZ[2] = A[2] - y
            mnMatrix lastA = A[LayersCount - 1]; // Dernière activation A[2]
            mnMatrix dZ = lastA.Subtract(y); // dZ représente dZ[l] à chaque étape

            // Boucle sur les couches en sens inverse : de l'indice 1 (Couche 2) à l'indice 0 (Couche 1)
            for (int l_index = LayersCount - 1; l_index >= 0; l_index--)
            {
                // 1. dZ = A - y
                // on utilissera le Z-cache, puisque les valeurs ont déjà été calculées.
                // mnMatrix dZ = A.Subtract(y);

                // Détermination de l'activation précédente A[l-1]
                // Si l_index = 0, A_prev = X (A[0]). Sinon, A_prev = A[l_index - 1].
                mnMatrix A_prev = (l_index == 0)
                    ? X
                    : A[l_index - 1];

                // dW est la dérivée de la perte par rapport aux poids.
                // dW[l] = 1 / m * dZ[l] * A[l - 1].T + lambda / m * W[l]

                mnMatrix dW_unregularized = dZ.Multiply(A_prev.Transpose());

                // Ajout de la régularisation L2 :Terme de régularisation : (Lambda / m) * W[l]
                mnMatrix dW_base = dW_unregularized.Multiply(m_inv);
                mnMatrix regularization_term = W[l_index].Multiply(Lambda * m_inv);

                // Gradient final
                dW[l_index] = dW_base.Add(regularization_term);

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
                    //appel de la fonction d'activation dérivée  par exe  sigmoidPrime  
                    mnMatrix ActivationPrime = Activations[l_index - 1].Derivative(Z_prev_cache);

                    // Mise à jour de dZ pour la prochaine itération : dZ[l-1]
                    dZ = ErrorPropagation.PointwiseMultiply(ActivationPrime);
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
            for (int l_index = 0; l_index < LayersCount; l_index++)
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
                if (i % (n_iter / 100) == 0 || i == n_iter - 1)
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

                    // Le nombre total d'échantillons (m) est le nombre de colonnes de la matrice (si format (1, m) ou (m, 1) après transposition)
                    // Comme nos labels sont (1, m) après la dernière transposition dans le loader:
                    int m = predictions.ColumnCount; // Assurez-vous d'utiliser la bonne dimension (RowCount ou ColumnCount)

                    // Calculer le nombre de la Classe 1
                    // La méthode Enumerate().Sum() additionne tous les éléments de la matrice.
                    int countClass1 = (int)predictions.Enumerate().Sum();

                    // Calculer le nombre de la Classe 0
                    int countClass0 = m - countClass1;

                    // affichage périodique
                    if (TrainProgress != null)
                    {
                        int percent = (int)((i + 1) * 100.0 / n_iter);
                        string message = $"Épocs {i + 1}/{n_iter} | Perte: {currentLoss:F5} | Précision: {currentAccuracy:P2} | Répartition 0:{countClass0}, 1:{countClass1}";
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
