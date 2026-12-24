// SCMeTA2: bounded transfer of Thermo RAW centroids via the installed vendor API.
// The .NET reader remains responsible for every decoded mass and intensity.
using System;
using System.IO;
using ThermoFisher.CommonCore.Data.Interfaces;

namespace SCMeTALocal.V2
{
    public sealed class CentroidWriter : IDisposable
    {
        private readonly Stream output;
        private byte[] row = new byte[16384];
        private readonly int first;
        private int frame = -1;
        private int next;
        public readonly int[] Scans, Frames, Lengths;
        public readonly double[] RT, TIC;
        public int Count { get; private set; }

        public CentroidWriter(string destination, int firstScan, int lastScan, bool includeTic)
            : this(firstScan, lastScan, includeTic)
        {
            output = new FileStream(destination, FileMode.CreateNew, FileAccess.Write,
                                    FileShare.None, 1048576, FileOptions.SequentialScan);
        }

        private CentroidWriter(int firstScan, int lastScan, bool includeTic)
        {
            int size = checked(lastScan - firstScan + 1);
            first = next = firstScan;
            Scans = new int[size];
            Frames = new int[size];
            Lengths = new int[size];
            RT = new double[size];
            TIC = includeTic ? new double[size] : null;
        }

        private CentroidWriter(int firstScan, int lastScan, bool includeTic, MemoryStream stream)
            : this(firstScan, lastScan, includeTic)
        {
            output = stream;
        }

        // Thermo's thread manager gives each worker its own reader and cursor.
        // The existing per-scan decoding and float32 accumulation stay identical.
        public static CentroidWriter DecodeBlock(IRawFileThreadManager manager, int start, int end, bool tic)
        {
            var stream = new MemoryStream(1024 * 1024);
            using (var raw = manager.CreateThreadAccessor())
            {
                if (!raw.IsOpen || raw.IsError || raw.InAcquisition)
                    throw new IOException("Unavailable RAW thread accessor.");
                raw.SelectInstrument(ThermoFisher.CommonCore.Data.Business.Device.MS, 1);
                var part = new CentroidWriter(start, end, tic, stream);
                if (!part.WriteThrough(raw, end))
                    throw new InvalidDataException("Missing RAW centroid stream.");
                return part;
            }
        }

        // Only the calling thread joins blocks. Offsets include skipped MS2 scans.
        public void AppendBlock(CentroidWriter part)
        {
            if (part.first != next || part.next - first > Scans.Length)
                throw new InvalidDataException("Non-contiguous RAW block.");
            ((MemoryStream)part.output).WriteTo(output);
            int offset = part.first - first;
            for (int i = 0; i < part.Count; i++)
            {
                Frames[Count] = offset + part.Frames[i];
                Scans[Count] = part.Scans[i];
                Lengths[Count] = part.Lengths[i];
                RT[Count] = part.RT[i];
                if (TIC != null) TIC[Count] = part.TIC[i];
                Count++;
            }
            next = part.next;
        }

        // An incomplete centroid stream invalidates the cache for this file.
        // In that case the caller reverts to the ordinary per-spectrum reader.
        public bool WriteThrough(IRawDataPlus raw, int lastScan)
        {
            if (lastScan - first >= Scans.Length) throw new ArgumentOutOfRangeException("lastScan");
            while (next <= lastScan)
            {
                int scan = next++;
                var filter = raw.GetFilterForScanNumber(scan);
                if (filter == null || String.IsNullOrEmpty(filter.ToString())) return false;
                ++frame;
                if ((int)filter.MSOrder != 1) continue;

                var native = raw.GetCentroidStream(scan, false);
                if (native == null || native.Length == 0) return false;
                double[] mass = native.Masses, height = native.Intensities;
                int n = mass.Length;
                if (n == 0 || n != height.Length) return false;
                int bytes = checked(n * 12);
                if (row.Length < bytes) row = new byte[bytes];
                Buffer.BlockCopy(mass, 0, row, 0, 8 * n);
                // Layout used by NativeFrames: n float64 masses then n float32 heights.
                unsafe
                {
                    fixed (byte* start = row)
                    {
                        float* dst = (float*)(start + 8 * n);
                        double previous = Double.NegativeInfinity;
                        for (int i = 0; i < n; ++i)
                        {
                            double m = mass[i];
                            if (!(m >= previous) || Double.IsInfinity(m)) return false;
                            previous = m;
                            dst[i] = (float)height[i];
                        }
                    }
                }
                output.Write(row, 0, bytes);
                if (TIC != null)
                {
                    var stats = raw.GetScanStatsForScanNumber(scan);
                    double[] samples = (stats.IsCentroidScan && stats.SpectrumPacketType.ToString() == "FtCentroid")
                        ? height : raw.GetSegmentedScanFromScanNumber(scan, stats).Intensities;
                    // Match OpenMS float32 peak storage and left-to-right summation.
                    // The vendor's TIC field measures a different quantity.
                    float total = 0.0f;
                    for (int k = 0; k < samples.Length; ++k)
                        total = (float)(total + (float)samples[k]);
                    TIC[Count] = total;
                }
                RT[Count] = raw.RetentionTimeFromScanNumber(scan) * 60.0;
                Frames[Count] = frame;
                Scans[Count] = scan;
                Lengths[Count] = n;
                ++Count;
            }
            return true;
        }
        public void Dispose() { output.Dispose(); }
    }
}

