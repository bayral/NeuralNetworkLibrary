using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace NeuralNetworkLibrary
{
    public enum WeightInitType
    {
        Xavier, // Pour Sigmoïde/Tanh 
        LeCun,   // Pour un meilleur contrôle de la variance 
        SimpleRandom, // aleatoire pure 
    }

    // Interface 
    public interface IWeightInitializer
    {
        double GetLimit(int n_prev, int n_curr);
    }

    // Stratégie Xavier/Glorot
    public class XavierInitializer : IWeightInitializer
    {
        public double GetLimit(int n_prev, int n_curr)
        {
            return Math.Sqrt(6.0 / (n_prev + n_curr));
        }
    }

    // Stratégie LeCun
    public class LeCunInitializer : IWeightInitializer
    {
        public double GetLimit(int n_prev, int n_curr)
        {
            // Utilisation de 1/sqrt(N_in)
            return Math.Sqrt(1.0 / n_prev);
        }
    }

    // Stratégie Simple Random
    public class SimpleRandomInitializer : IWeightInitializer
    {
        public double GetLimit(int n_prev, int n_curr)
        {
            // Utilise 1 comme borne maximale, résultant en un intervalle [-1, 1] 
            // dans votre fonction InitializeParameters : [-limit, limit].
            return 1.0;
        }
    }

    //factory pour créer des initialisateurs de poids
    public static class WeightInitializerFactory
    {
        public static IWeightInitializer Create(WeightInitType type)
        {
            return type switch
            {
                WeightInitType.Xavier => new XavierInitializer(),
                WeightInitType.LeCun => new LeCunInitializer(),
                WeightInitType.SimpleRandom => new SimpleRandomInitializer(),
                _ => new XavierInitializer(), // Fallback
            };
        }
    }

    
}
