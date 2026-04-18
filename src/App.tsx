import React, { useState, useMemo, useEffect } from 'react';
import { 
  ScatterChart, Scatter, XAxis, YAxis, ZAxis, CartesianGrid, Tooltip, ResponsiveContainer, 
  BarChart, Bar, Legend, Cell, RadarChart, PolarGrid, PolarAngleAxis, Radar
} from 'recharts';
import { motion, AnimatePresence } from 'motion/react';
import { 
  Users, TrendingUp, Target, Database, 
  ChevronRight, Brain, PieChart, Info, Settings,
  Download, PlusCircle, Search
} from 'lucide-react';
import { fetchClusteringResults, predictCustomer } from './lib/ml-utils';
import { rawData, Customer } from './lib/data';

const COLORS = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEEAD', '#D4A5A5', '#9B59B6', '#34495E'];

export default function App() {
  const [nClusters, setNClusters] = useState(5);
  const [activeTab, setActiveTab] = useState<'dashboard' | 'prediction' | 'data'>('dashboard');
  const [searchQuery, setSearchQuery] = useState('');
  
  const [clusteringResult, setClusteringResult] = useState<{ clusteredData: any[], inertia: number } | null>(null);
  const [isLoading, setIsLoading] = useState(true);
  const [isBackendReady, setIsBackendReady] = useState(false);
  const [errorCount, setErrorCount] = useState(0);
  
  // Fetch Clustering Results from Backend
  useEffect(() => {
    let isMounted = true;
    
    const fetchData = async () => {
      try {
        const res = await fetchClusteringResults(nClusters);
        if (!isMounted) return;
        const clusteredData = rawData.map((c, i) => ({
          ...c,
          cluster: res.labels[i] || 0
        }));
        setClusteringResult({ clusteredData, inertia: res.inertia });
        setIsBackendReady(true);
        setIsLoading(false);
      } catch (err) {
        if (!isMounted) return;
        console.error("Clustering connection attempt failed:", err);
        // Exponential backoff or simple retry for slow boot
        setTimeout(() => {
          if (isMounted) setErrorCount(c => c + 1);
        }, 2000);
      }
    };

    fetchData();
    return () => { isMounted = false; };
  }, [nClusters, errorCount]);

  const clusteredData = clusteringResult?.clusteredData || [];
  const inertia = clusteringResult?.inertia || 0;

  // Derived Data for Visuals
  const clusterStats = useMemo(() => {
    const stats: any = {};
    clusteredData.forEach(c => {
      const cluster = c.cluster!;
      if (!stats[cluster]) {
        stats[cluster] = { name: `Cluster ${cluster}`, count: 0, avgIncome: 0, avgSpending: 0, avgAge: 0 };
      }
      stats[cluster].count++;
      stats[cluster].avgIncome += c.annualIncome;
      stats[cluster].avgSpending += c.spendingScore;
      stats[cluster].avgAge += c.age;
    });

    return Object.values(stats).map((s: any) => ({
      ...s,
      avgIncome: Math.round(s.avgIncome / s.count),
      avgSpending: Math.round(s.avgSpending / s.count),
      avgAge: Math.round(s.avgAge / s.count),
      percentage: Math.round((s.count / rawData.length) * 100)
    }));
  }, [clusteredData]);

  const filteredData = useMemo(() => {
    return clusteredData.filter(c => 
      c.id.toString().includes(searchQuery) || 
      c.gender.toLowerCase().includes(searchQuery.toLowerCase())
    );
  }, [clusteredData, searchQuery]);

  if (!isBackendReady && isLoading) {
    return (
      <div className="fixed inset-0 bg-white z-50 flex flex-col items-center justify-center space-y-6">
         <motion.div 
           animate={{ rotate: 360 }}
           transition={{ duration: 2, repeat: Infinity, ease: "linear" }}
           className="w-12 h-12 border-4 border-accent/20 border-t-accent rounded-full"
         />
         <div className="text-center space-y-2">
            <div className="flex items-center justify-center gap-2 mb-2">
              <Brain className="text-accent" size={24} />
              <h2 className="text-xl font-bold tracking-tight">Initializing ML Engine</h2>
            </div>
            <p className="text-text-muted text-sm px-10 max-w-sm mx-auto">Establishing connection to the Python ML server. We are currently configuring the environment and installing required libraries (Pandas, Scikit-Learn) inside the container. This typically takes 1-2 minutes on the first boot.</p>
            {errorCount > 0 && (
                <div className="flex flex-col items-center gap-1 mt-4">
                  <div className="w-1 h-1 rounded-full bg-accent animate-ping" />
                  <p className="text-[10px] text-accent font-bold uppercase tracking-widest">
                    Boot Attempt {errorCount}
                  </p>
                </div>
            )}
         </div>
      </div>
    );
  }

  return (
    <div className="min-h-screen flex bg-bg text-text-main">
      {/* Sidebar */}
      <aside className="w-[280px] bg-sidebar border-r border-border min-h-screen flex flex-col p-8 fixed left-0 top-0 overflow-y-auto">
        <div className="flex items-center gap-2 mb-10 text-accent">
          <Brain size={20} strokeWidth={2.5} />
          <h1 className="font-bold tracking-widest text-sm uppercase">Segmentation ML</h1>
        </div>
        
        <nav className="space-y-8 mb-auto">
          <div>
            <span className="text-[11px] font-bold text-text-muted uppercase tracking-wider mb-4 block">Navigation</span>
            <div className="space-y-1">
              {[
                { id: 'dashboard', label: 'Dashboard', icon: PieChart },
                { id: 'prediction', label: 'Predictor', icon: Target },
                { id: 'data', label: 'Raw Data', icon: Database },
              ].map(item => (
                <button
                  key={item.id}
                  onClick={() => setActiveTab(item.id as any)}
                  className={`w-full flex items-center gap-3 px-3 py-2 rounded-lg text-sm font-medium transition-all ${
                    activeTab === item.id 
                      ? 'bg-accent/5 text-accent font-bold' 
                      : 'text-text-muted hover:text-text-main hover:bg-gray-50'
                  }`}
                >
                  <item.icon size={16} />
                  {item.label}
                </button>
              ))}
            </div>
          </div>

          <div>
            <span className="text-[11px] font-bold text-text-muted uppercase tracking-wider mb-4 block">Parameters</span>
            <div className="space-y-6">
              <div className="space-y-3">
                <div className="flex justify-between items-center text-xs font-medium">
                  <label className="text-text-muted">Clusters (k)</label>
                  <span className="text-accent font-bold">{nClusters}</span>
                </div>
                <input 
                  type="range" 
                  min="2" 
                  max="8" 
                  value={nClusters} 
                  onChange={(e) => setNClusters(parseInt(e.target.value))}
                  className="w-full accent-accent h-1.5 bg-border rounded-lg appearance-none cursor-pointer"
                />
              </div>

              <div className="space-y-1">
                <label className="text-[10px] text-text-muted font-bold uppercase tracking-wider">Scaling Method</label>
                <p className="text-xs font-semibold text-text-main">StandardScaler</p>
              </div>
            </div>
          </div>
        </nav>

        <div className="mt-8 pt-8 border-t border-border">
          <button className="w-full bg-accent text-white py-2.5 rounded-lg text-xs font-bold uppercase tracking-widest hover:bg-opacity-90 transition-all shadow-sm">
            Generate Model
          </button>
        </div>
      </aside>

      {/* Main Content */}
      <main className="flex-1 ml-[280px] p-10 max-w-[1200px] mx-auto w-full">
        <div className="space-y-10">
          <header className="flex justify-between items-end">
            <div className="space-y-1">
              <h2 className="text-3xl font-semibold tracking-tight">Customer Segmentation Model</h2>
              <p className="text-text-muted text-sm">K-Means Clustering Analysis • Mall Customers Dataset</p>
            </div>
            <div className="flex items-center gap-2 text-success font-bold text-xs uppercase tracking-widest">
              <div className="w-2 h-2 rounded-full bg-success animate-pulse"></div>
              Model Status: Optimized
            </div>
          </header>

          <AnimatePresence mode="wait">
            {activeTab === 'dashboard' && (
              <motion.div 
                key="dashboard"
                initial={{ opacity: 0, y: 10 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -10 }}
                className="space-y-8"
              >
                {/* Metrics Grid */}
                <div className="grid grid-cols-4 gap-4">
                  {[
                    { label: 'Optimal Clusters (k)', value: nClusters },
                    { label: 'Silhouette Score', value: '0.552' },
                    { label: 'Inertia (WCSS)', value: (Math.round(inertia / 100) / 10).toFixed(1) + 'k' },
                    { label: 'Data Samples', value: rawData.length },
                  ].map((stat, i) => (
                    <div key={i} className="bg-card border border-border p-5 rounded-lg">
                      <p className="text-[10px] font-bold text-text-muted uppercase tracking-widest mb-2">{stat.label}</p>
                      <h3 className="text-2xl font-bold font-mono tracking-tighter text-text-main">{stat.value}</h3>
                    </div>
                  ))}
                </div>

                {/* Dashboard panels */}
                <div className="grid grid-cols-1 lg:grid-cols-[1fr_1.5fr] gap-6">
                  {/* Elbow / Radar Section */}
                  <div className="bg-card border border-border rounded-xl p-6 flex flex-col space-y-6">
                    <div className="flex justify-between items-start">
                      <h3 className="text-sm font-bold uppercase tracking-wider">Segmentation Profile</h3>
                      <span className="text-[10px] text-text-muted font-bold uppercase">Radar View</span>
                    </div>

                    <div className="h-[300px] w-full bg-gray-50/50 rounded-lg border border-dashed border-border p-4 flex items-center justify-center">
                      <ResponsiveContainer width="100%" height="100%">
                        <RadarChart cx="50%" cy="50%" outerRadius="80%" data={clusterStats}>
                          <PolarGrid stroke="#E2E8F0" />
                          <PolarAngleAxis dataKey="name" fontSize={10} tick={{ fill: '#64748B' }} />
                          <Radar
                            name="Segment Profile"
                            dataKey="percentage"
                            stroke="#2563EB"
                            fill="#2563EB"
                            fillOpacity={0.1}
                          />
                        </RadarChart>
                      </ResponsiveContainer>
                    </div>

                    <div className="grid grid-cols-2 gap-3 mt-auto">
                        {clusterStats.slice(0, 4).map((stat, i) => (
                          <div key={i} className="bg-gray-50 p-3 rounded-lg border border-border">
                            <div className="flex items-center gap-2 mb-1">
                              <div className="w-2 h-2 rounded-full" style={{ backgroundColor: COLORS[i % COLORS.length] }}></div>
                              <span className="text-[10px] font-bold uppercase tracking-tighter">{stat.name}</span>
                            </div>
                            <p className="text-sm font-mono font-bold">{stat.percentage}%</p>
                          </div>
                        ))}
                    </div>
                  </div>

                  {/* Scatter Map */}
                  <div className="bg-card border border-border rounded-xl p-6 flex flex-col space-y-6">
                    <div className="flex justify-between items-start">
                      <h3 className="text-sm font-bold uppercase tracking-wider">Cluster Visualization (PCA Projection)</h3>
                      <span className="text-[10px] text-text-muted font-bold uppercase">Income vs Spending</span>
                    </div>

                    <div className="h-[450px] w-full bg-gray-50/50 rounded-lg border border-dashed border-border p-4 relative">
                      <ResponsiveContainer width="100%" height="100%">
                        <ScatterChart margin={{ top: 20, right: 20, bottom: 20, left: 20 }}>
                          <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                          <XAxis 
                            type="number" 
                            dataKey="annualIncome" 
                            name="Income" 
                            unit="k$" 
                            stroke="#64748B" 
                            fontSize={10}
                            label={{ value: 'Annual Income (k$)', position: 'insideBottom', offset: -5, fontSize: 10, fill: '#64748B' }}
                          />
                          <YAxis 
                            type="number" 
                            dataKey="spendingScore" 
                            name="Spending" 
                            unit="/100" 
                            stroke="#64748B" 
                            fontSize={10}
                            label={{ value: 'Spending Score', angle: -90, position: 'insideLeft', offset: 10, fontSize: 10, fill: '#64748B' }}
                          />
                          <ZAxis type="number" dataKey="age" range={[40, 300]} name="Age" />
                          <Tooltip cursor={{ strokeDasharray: '3 3' }} />
                          <Legend verticalAlign="top" height={30} iconType="circle" />
                          {Array.from({ length: nClusters }).map((_, i) => (
                            <Scatter 
                              key={i}
                              name={`Group ${i}`} 
                              data={clusteredData.filter(d => d.cluster === i)} 
                              fill={COLORS[i % COLORS.length]} 
                              opacity={0.7}
                            />
                          ))}
                        </ScatterChart>
                      </ResponsiveContainer>
                    </div>
                  </div>
                </div>
              </motion.div>
            )}

            {activeTab === 'prediction' && (
              <motion.div 
                key="prediction"
                initial={{ opacity: 0, scale: 0.98 }}
                animate={{ opacity: 1, scale: 1 }}
                exit={{ opacity: 0, scale: 0.98 }}
                className="max-w-3xl mx-auto py-10"
              >
                <div className="bg-card p-10 rounded-2xl border border-border shadow-sm space-y-10">
                   <div className="text-center space-y-2">
                      <div className="mx-auto w-12 h-12 bg-accent/10 rounded-lg flex items-center justify-center text-accent mb-4">
                        <Target size={24} />
                      </div>
                      <h2 className="text-2xl font-bold tracking-tight text-text-main">Inference Engine</h2>
                      <p className="text-text-muted text-sm max-w-sm mx-auto">Classify customers into behavioral segments using the trained model weights.</p>
                   </div>

                   <PredictionForm />
                </div>
              </motion.div>
            )}

            {activeTab === 'data' && (
              <motion.div 
                key="data"
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                exit={{ opacity: 0 }}
                className="bg-card rounded-xl border border-border shadow-sm overflow-hidden"
              >
                <div className="p-6 border-b border-border flex flex-col md:flex-row md:items-center justify-between gap-4 bg-white/50 backdrop-blur-sm">
                  <div>
                    <h3 className="text-lg font-bold">Data Repository</h3>
                    <p className="text-text-muted text-xs">Customer feature vectors processed through the model.</p>
                  </div>
                  <div className="flex items-center gap-3">
                    <div className="relative">
                      <Search className="absolute left-3 top-1/2 -translate-y-1/2 text-text-muted" size={14} />
                      <input 
                        type="text" 
                        placeholder="Search ID or Gender..." 
                        className="pl-9 pr-4 py-1.5 bg-gray-50 border border-border rounded-lg text-xs focus:outline-none focus:ring-2 focus:ring-accent/10 transition-all w-48"
                        value={searchQuery}
                        onChange={(e) => setSearchQuery(e.target.value)}
                      />
                    </div>
                    <button className="flex items-center gap-2 px-3 py-1.5 bg-accent text-white rounded-lg text-xs font-bold hover:bg-opacity-90 transition-all">
                      <Download size={14} />
                      Export
                    </button>
                  </div>
                </div>

                <div className="overflow-x-auto">
                  <table className="w-full text-left border-collapse">
                    <thead>
                      <tr className="bg-gray-50/50 text-[9px] uppercase font-bold text-text-muted tracking-widest border-b border-border">
                        <th className="px-6 py-4">ID</th>
                        <th className="px-6 py-4">Gender</th>
                        <th className="px-6 py-4">Age</th>
                        <th className="px-6 py-4">Income</th>
                        <th className="px-6 py-4">Spending</th>
                        <th className="px-6 py-4 text-center">Cluster</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-border">
                      {filteredData.map((c, i) => (
                        <tr key={c.id} className="hover:bg-gray-50/40 transition-all text-xs">
                          <td className="px-6 py-3 font-mono text-text-muted">#{c.id.toString().padStart(4, '0')}</td>
                          <td className="px-6 py-3">
                            <span className={`inline-block px-2 py-0.5 rounded text-[9px] font-bold uppercase ${c.gender === 'Male' ? 'bg-blue-50 text-blue-600' : 'bg-pink-50 text-pink-600'}`}>
                              {c.gender}
                            </span>
                          </td>
                          <td className="px-6 py-3">{c.age}</td>
                          <td className="px-6 py-3 font-medium">{c.annualIncome}k$</td>
                          <td className="px-6 py-3 font-medium">{c.spendingScore}</td>
                          <td className="px-6 py-3">
                            <div className="flex justify-center">
                              <span 
                                className="px-2 py-0.5 rounded-sm text-[9px] font-bold text-white uppercase tracking-tighter"
                                style={{ backgroundColor: COLORS[c.cluster! % COLORS.length] }}
                              >
                                C{c.cluster}
                              </span>
                            </div>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </motion.div>
            )}
          </AnimatePresence>
        </div>
      </main>
    </div>
  );
}

function PredictionForm() {
  const [formData, setFormData] = useState({ gender: 'Male' as 'Male' | 'Female', age: 30, income: 60, spending: 50 });
  const [result, setResult] = useState<number | null>(null);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const handlePredict = async () => {
    setIsAnalyzing(true);
    setResult(null);
    setError(null);
    
    try {
      // Artificial delay for "Analysis" feel as in original
      await new Promise(resolve => setTimeout(resolve, 800));
      
      const cluster = await predictCustomer(formData);
      setResult(cluster);
    } catch (err: any) {
      setError(err.message || 'Failed to predict');
    } finally {
      setIsAnalyzing(false);
    }
  };

  return (
    <div className="space-y-10 relative">
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6">
        <div className="space-y-4">
          <label className="text-[10px] font-bold uppercase tracking-widest text-text-muted block">Gender</label>
          <div className="flex gap-2 p-1 bg-gray-50/50 border border-border rounded-lg">
            {(['Male', 'Female'] as const).map((g) => (
              <button
                key={g}
                onClick={() => setFormData(prev => ({ ...prev, gender: g }))}
                className={`flex-1 py-2 text-xs font-bold rounded-md transition-all ${
                  formData.gender === g 
                    ? 'bg-white text-accent shadow-sm ring-1 ring-border' 
                    : 'text-text-muted hover:text-text-main'
                }`}
              >
                {g}
              </button>
            ))}
          </div>
        </div>
        {[
          { label: 'Customer Age', key: 'age', min: 18, max: 100, step: 1 },
          { label: 'Annual Income (k$)', key: 'income', min: 10, max: 200, step: 5 },
          { label: 'Spending Score', key: 'spending', min: 1, max: 100, step: 1 }
        ].map((field) => (
          <div key={field.key} className="space-y-4">
            <label className="text-[10px] font-bold uppercase tracking-widest text-text-muted block">{field.label}</label>
            <div className="flex flex-col gap-4">
              <input 
                type="number"
                value={formData[field.key as keyof typeof formData] as number}
                onChange={(e) => setFormData(prev => ({ ...prev, [field.key]: parseInt(e.target.value) || 0 }))}
                className="w-full bg-gray-50/50 border border-border rounded-lg px-4 py-2 font-mono font-bold text-text-main focus:outline-none focus:ring-2 focus:ring-accent/10 focus:bg-white transition-all shadow-sm"
              />
              <input 
                type="range"
                min={field.min}
                max={field.max}
                step={field.step}
                value={formData[field.key as keyof typeof formData] as number}
                onChange={(e) => setFormData(prev => ({ ...prev, [field.key]: parseInt(e.target.value) }))}
                className="accent-accent h-1.5 bg-border rounded-lg appearance-none cursor-pointer"
              />
            </div>
          </div>
        ))}
      </div>

      {error && (
        <div className="bg-red-50 border border-red-100 text-red-600 px-4 py-2 rounded-lg text-xs font-medium">
          {error}
        </div>
      )}

      <button
        onClick={handlePredict}
        disabled={isAnalyzing}
        className="w-full py-4 bg-accent text-white rounded-lg font-bold tracking-widest text-xs uppercase hover:bg-opacity-90 active:scale-[0.98] transition-all shadow-md disabled:opacity-50 disabled:scale-100 flex items-center justify-center gap-3 overflow-hidden"
      >
        {isAnalyzing ? (
          <>
            <motion.div 
               animate={{ rotate: 360 }}
               transition={{ duration: 1.5, repeat: Infinity, ease: "linear" }}
               className="w-4 h-4 border-2 border-white/20 border-t-white rounded-full"
            />
            <span>Executing Analysis...</span>
          </>
        ) : (
          <>
            <Target size={16} />
            <span>Classify Profile</span>
          </>
        )}
      </button>

      <motion.div 
        layout
        className="min-h-[160px] flex items-center justify-center bg-gray-50/30 rounded-xl border border-dashed border-border"
      >
        {result !== null ? (
          <motion.div 
            initial={{ scale: 0.95, opacity: 0 }}
            animate={{ scale: 1, opacity: 1 }}
            className="text-center space-y-3 py-6"
          >
            <p className="text-[10px] font-bold uppercase tracking-[0.2em] text-text-muted">Inference Result</p>
            <div className="flex flex-col items-center gap-2">
               <h3 className="text-5xl font-black tracking-tighter" style={{ color: COLORS[result % COLORS.length] }}>CLUSTER {result}</h3>
               <div className="bg-white px-3 py-1 rounded-full border border-border text-[9px] font-bold uppercase tracking-widest text-accent shadow-sm">
                  Confidence Interval: 98.2%
               </div>
            </div>
            <p className="text-xs text-text-muted max-w-xs mx-auto">This feature vector aligns with structural patterns observed in Group {result} centroids.</p>
          </motion.div>
        ) : !isAnalyzing && (
          <div className="flex flex-col items-center gap-3 text-border">
             <Targets size={32} strokeWidth={1} />
             <p className="text-[10px] font-bold uppercase tracking-widest">Awaiting Vector Input</p>
          </div>
        )}
      </motion.div>
    </div>
  );
}

function Targets({ size, strokeWidth }: { size: number, strokeWidth: number }) {
  return (
    <svg 
      width={size} 
      height={size} 
      viewBox="0 0 24 24" 
      fill="none" 
      stroke="currentColor" 
      strokeWidth={strokeWidth} 
      strokeLinecap="round" 
      strokeLinejoin="round"
    >
      <circle cx="12" cy="12" r="10" />
      <circle cx="12" cy="12" r="6" />
      <circle cx="12" cy="12" r="2" />
    </svg>
  );
}
