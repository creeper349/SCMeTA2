// Read one bounded MS1 block per independent Thermo cursor. Materialize
// profile coordinates only for the scans selected for ordered summation.
using System;
using ThermoFisher.CommonCore.Data.Interfaces;
using ThermoFisher.CommonCore.Data.Business;
using ThermoFisher.CommonCore.RawFileReader;

namespace SCMeTALocal.V5
{
    public sealed class FusedBlock
    {
        public readonly double[] TIC;
        public readonly double[][] Mass, Height;
        public int Count;
        internal FusedBlock(int length)
        {
            TIC = new double[length];
            Mass = new double[length][];
            Height = new double[length][];
        }
    }

    public sealed class FusedReader : IDisposable
    {
        private readonly IRawFileThreadManager manager;
        private readonly int[] scans;
        private readonly bool[] selected;

        public FusedReader(string path, int[] numbers, int[] subset)
        {
            scans = numbers;
            selected = new bool[scans.Length];
            int j = 0;
            for (int i = 0; i < scans.Length; ++i)
            {
                if (i > 0 && scans[i] <= scans[i-1])
                    throw new ArgumentException("Expected increasing MS1 scans");
                if (j < subset.Length && subset[j] == scans[i])
                {
                    selected[i] = true;
                    ++j;
                }
            }
            if (j != subset.Length) throw new ArgumentException("Invalid selection");
            manager = RawFileReaderAdapter.ThreadedFileFactory(path);
        }

        public FusedBlock Read(int start, int length)
        {
            var block = new FusedBlock(length);
            using (var raw = manager.CreateThreadAccessor())
            {
                if (!raw.IsOpen || raw.IsError || raw.InAcquisition)
                    throw new InvalidOperationException("Unavailable or acquiring RAW");
                raw.SelectInstrument(Device.MS, 1);
                for (int i = 0; i < length; ++i)
                {
                    int scan = scans[start+i];
                    bool keep = selected[start+i];
                    var stats = raw.GetScanStatsForScanNumber(scan);
                    double[] x = null, y;
                    if (stats.IsCentroidScan && stats.SpectrumPacketType.ToString() == "FtCentroid")
                    {
                        var stream = raw.GetCentroidStream(scan, false);
                        if (keep) x = stream.Masses;
                        y = stream.Intensities;
                    }
                    else
                    {
                        var stream = raw.GetSegmentedScanFromScanNumber(scan, stats);
                        if (keep) x = stream.Positions;
                        y = stream.Intensities;
                    }
                    // Match RawBridge's left-to-right float32 total exactly.
                    float total = 0.0f;
                    for (int k = 0; k < y.Length; ++k)
                        total = (float)(total + (float)y[k]);
                    block.TIC[i] = total;
                    if (!keep) continue;
                    if (x == null || x.Length != y.Length || x.Length < 2)
                        throw new InvalidOperationException("Incomplete scan");
                    var rounded = new double[y.Length];
                    for (int k = 0; k < y.Length; ++k) rounded[k] = (double)(float)y[k];
                    block.Mass[block.Count] = x;
                    block.Height[block.Count] = rounded;
                    ++block.Count;
                }
            }
            return block;
        }

        public void Dispose() { manager.Dispose(); }
    }
}
