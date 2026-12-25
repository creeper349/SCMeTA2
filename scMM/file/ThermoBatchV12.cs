using System;
using System.IO;
using System.Runtime.CompilerServices;
using System.Threading.Tasks;
using ThermoFisher.CommonCore.Data.Business;
using ThermoFisher.CommonCore.Data.FilterEnums;
using ThermoFisher.CommonCore.Data.Interfaces;
using ThermoFisher.CommonCore.RawFileReader;

namespace Scmeta.V12.Raw
{
    public sealed class Batch
    {
        public int[] Numbers, Levels, Polarity, Offsets;
        public byte[] IsCentroid;
        public double[] Rt, Mz;
        public float[] Tic, I, Reference;
        public int Workers, LiteCount;
        internal readonly double[][] Mass, Height;

        internal Batch(int[] numbers, bool index, bool peaks)
        {
            int n = numbers.Length;
            Numbers = numbers;
            if (index)
            {
                Levels = new int[n];
                Polarity = new int[n];
                IsCentroid = new byte[n];
                Rt = new double[n];
            }
            else Tic = new float[n];
            if (peaks)
            {
                Mass = new double[n][];
                Height = new double[n][];
            }
        }

        // Empty scan filters are ignored, as in the original sequential reader.
        internal void Compact()
        {
            int dst = 0;
            for (int i = 0; i < Numbers.Length; ++i)
            {
                if (Numbers[i] < 0) continue;
                if (dst != i)
                {
                    Numbers[dst] = Numbers[i];
                    Levels[dst] = Levels[i];
                    Polarity[dst] = Polarity[i];
                    IsCentroid[dst] = IsCentroid[i];
                    Rt[dst] = Rt[i];
                    if (Mass != null)
                    {
                        Mass[dst] = Mass[i];
                        Height[dst] = Height[i];
                    }
                }
                ++dst;
            }
            Array.Resize(ref Numbers, dst);
            Array.Resize(ref Levels, dst);
            Array.Resize(ref Polarity, dst);
            Array.Resize(ref IsCentroid, dst);
            Array.Resize(ref Rt, dst);
        }

        private static int Nearest(double[] x, double target, double ppm)
        {
            int low = 0, high = x.Length;
            while (low < high)
            {
                int mid = (low + high) / 2;
                if (x[mid] < target) low = mid + 1;
                else high = mid;
            }
            int left = Math.Max(0, low - 1), right = Math.Min(x.Length - 1, low);
            int best = Math.Abs(x[left] - target) <= Math.Abs(x[right] - target) ? left : right;
            return Math.Abs(x[best] - target) / target * 1e6 <= ppm ? best : -1;
        }

        // Workers write fixed scan slots. Packing in acquisition order keeps the
        // profile sum and the inline signal independent of worker completion order.
        internal void Pack(double[] targets, double ppm)
        {
            if (Mass == null) return;
            int n = Numbers.Length;
            Offsets = new int[n + 1];
            for (int i = 0; i < n; ++i)
                Offsets[i+1] = checked(Offsets[i] + (Mass[i] == null ? 0 : Mass[i].Length));
            Mz = new double[Offsets[n]];
            I = new float[Offsets[n]];
            if (targets != null && targets.Length > 0) Reference = new float[checked(n * targets.Length)];
            for (int i = 0; i < n; ++i)
            {
                int start = Offsets[i];
                double[] x = Mass[i], y = Height[i];
                if (x == null || x.Length == 0)
                {
                    Reference = null;
                    continue;
                }
                Array.Copy(x, 0, Mz, start, x.Length);
                for (int k = 0; k < x.Length; ++k) I[start + k] = (float)y[k];
                if (Reference == null) continue;
                // A Centroid-mode frame is reconstructed to Profile by FrameProfiles.
                // A missing table or unsorted row must use the ordinary EIC path.
                if (IsCentroid[i] != 0 || !Sorted(x))
                {
                    Reference = null;
                    continue;
                }
                for (int k = 0; k < targets.Length; ++k)
                {
                    int peak = Nearest(x, targets[k], ppm);
                    if (peak >= 0) Reference[i * targets.Length + k] = I[start + peak];
                }
            }
        }

        private static bool Sorted(double[] x)
        {
            double previous = Double.NegativeInfinity;
            foreach (double mass in x)
            {
                if (!(mass >= previous) || Double.IsInfinity(mass)) return false;
                previous = mass;
            }
            return true;
        }
    }

    public sealed class Reader : IDisposable
    {
        private readonly IRawFileThreadManager manager;
        private readonly IRawDataPlus file;
        public int WorkerLimit { get; set; }
        private readonly double[] targets;
        private readonly double ppm;
        private volatile bool lite;
        public readonly int First, Last;
        public readonly string Model, Name;
        public readonly DateTime CreationDate;

        public Reader(string path, int workers, double[] targets, double ppm)
        {
            WorkerLimit = workers;
            this.targets = targets;
            this.ppm = ppm;
            manager = RawFileReaderAdapter.ThreadedFileFactory(path);
            try
            {
                file = Accessor();
                lite = !file.IncludeReferenceAndExceptionData;
                First = file.RunHeaderEx.FirstSpectrum;
                Last = file.RunHeaderEx.LastSpectrum;
                var instrument = file.GetInstrumentData();
                Model = instrument.Model ?? "";
                Name = instrument.Name ?? "";
                CreationDate = file.FileHeader.CreationDate;
            }
            catch
            {
                Dispose();
                throw;
            }
        }

        private IRawDataPlus Accessor()
        {
            var raw = manager.CreateThreadAccessor();
            try
            {
                if (!raw.IsOpen || raw.IsError || raw.InAcquisition)
                    throw new IOException("Unavailable or acquiring Thermo RAW file.");
                raw.SelectInstrument(Device.MS, 1);
                return raw;
            }
            catch
            {
                raw.Dispose();
                throw;
            }
        }

        [MethodImpl(MethodImplOptions.NoInlining)]
        private static bool Simplified(IRawDataPlus raw, int scan, Batch batch, int row)
        {
            var peak = raw.GetSimplifiedCentroids(scan);
            if (peak == null || peak.Masses == null || peak.Masses.Length == 0 ||
                peak.Intensities == null || peak.Masses.Length != peak.Intensities.Length)
                return false;
            batch.Mass[row] = peak.Masses;
            batch.Height[row] = peak.Intensities;
            System.Threading.Interlocked.Increment(ref batch.LiteCount);
            return true;
        }

        private void Index(IRawDataPlus raw, int scan, Batch batch, int row)
        {
            var filter = raw.GetFilterForScanNumber(scan);
            if (filter == null || String.IsNullOrEmpty(filter.ToString()))
            {
                batch.Numbers[row] = -1;
                return;
            }
            var stats = raw.GetScanStatsForScanNumber(scan);
            batch.Levels[row] = (int)filter.MSOrder;
            batch.Polarity[row] = filter.Polarity == PolarityType.Positive ? 1 :
                                  filter.Polarity == PolarityType.Negative ? -1 : 0;
            batch.IsCentroid[row] = (byte)(stats.IsCentroidScan ? 1 : 0);
            batch.Rt[row] = stats.StartTime * 60.0;
            if (batch.Mass == null) return;
            if (lite && stats.SpectrumPacketType == SpectrumPacketType.FtProfile && !stats.IsCentroidScan)
            {
                try
                {
                    if (Simplified(raw, scan, batch, row)) return;
                }
                catch (Exception) { lite = false; }
            }
            var peaks = raw.GetCentroidStream(scan, false);
            if (peaks != null && peaks.Length > 0)
            {
                batch.Mass[row] = peaks.Masses;
                batch.Height[row] = peaks.Intensities;
            }
        }

        private void Profile(IRawDataPlus raw, int scan, Batch batch, int row)
        {
            var stats = raw.GetScanStatsForScanNumber(scan);
            bool ft = stats.IsCentroidScan && stats.SpectrumPacketType == SpectrumPacketType.FtCentroid;
            var peaks = ft ? raw.GetCentroidStream(scan, false) : null;
            double[] x, y;
            if (peaks != null && peaks.Length > 0)
            {
                x = peaks.Masses;
                y = peaks.Intensities;
            }
            else
            {
                var segment = raw.GetSegmentedScanFromScanNumber(scan, stats);
                x = segment.Positions;
                y = segment.Intensities;
            }
            if (batch.Mass != null)
            {
                batch.Mass[row] = x;
                batch.Height[row] = y;
            }
            float sum = 0;
            for (int k = 0; k < y.Length; ++k) sum += (float)y[k];
            batch.Tic[row] = sum;
        }

        private void Decode(Batch batch, Action<IRawDataPlus, int, Batch, int> read)
        {
            int count = batch.Numbers.Length;
            int lanes = Math.Min(Math.Min(16, Math.Max(1, WorkerLimit)), Math.Max(1, (count + 15) / 16));
            batch.Workers = lanes;
            Action<IRawDataPlus, int, int> decode = (raw, start, stop) =>
            {
                for (int i = start; i < stop; ++i)
                {
                    int scan = batch.Numbers[i];
                    try { read(raw, scan, batch, i); }
                    catch (Exception ex) { throw new IOException("RAW scan " + scan + ": " + ex.Message, ex); }
                }
            };
            if (lanes == 1) decode(file, 0, count);
            else Parallel.For(0, lanes, lane =>
            {
                using (var raw = Accessor())
                    decode(raw, lane * count / lanes, (lane + 1) * count / lanes);
            });
        }

        public Batch ReadIndex(int first, int last, bool centroids)
        {
            int[] scans = new int[last - first + 1];
            for (int i = 0; i < scans.Length; ++i) scans[i] = first + i;
            var batch = new Batch(scans, true, centroids);
            Decode(batch, Index);
            batch.Compact();
            batch.Pack(targets, ppm);
            return batch;
        }

        public Batch ReadProfiles(int[] scans, bool profile)
        {
            var batch = new Batch(scans, false, profile);
            Decode(batch, Profile);
            batch.Pack(null, 0);
            return batch;
        }

        public void Dispose()
        {
            if (file != null) file.Dispose();
            manager.Dispose();
        }
    }
}
