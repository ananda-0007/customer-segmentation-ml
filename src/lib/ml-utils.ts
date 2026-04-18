import { Customer } from './data';

export interface ModelMetrics {
  inertia: number;
  silhouette?: number; 
}

export interface Scaler {
  mean: number[];
  std: number[];
}

export async function predictCustomer(data: { gender: string; age: number; income: number; spending: number }) {
  const response = await fetch('/api/predict', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify(data),
  });

  if (!response.ok) {
    const errorData = await response.json();
    throw new Error(errorData.error || 'Prediction failed');
  }

  const result = await response.json();
  return result.cluster as number;
}

export async function fetchClusteringResults(nClusters: number) {
  const response = await fetch('/api/clustering', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({ n_clusters: nClusters }),
  });

  if (!response.ok) {
    throw new Error('Failed to fetch clustering results');
  }

  return await response.json();
}
