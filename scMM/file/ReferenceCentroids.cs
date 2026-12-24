// Decode each MS1 once and extract its single reference EIC while packing the cache.
// The NativeFrames replay format is unchanged (f64 m/z followed by f32 height).
using System;
using System.Collections.Generic;
using System.IO;
using System.Threading;
using System.Threading.Tasks;
using ThermoFisher.CommonCore.Data.Business;
using ThermoFisher.CommonCore.Data.Interfaces;

namespace SCMeTALocal.V6
{
    public sealed class ReferenceCentroids
    {
        private const int BlockSize = 96;
        private sealed class Block
        {
            public byte[] Data = new byte[1024 * 1024];
            public int Size;

            public unsafe float Append(double[] mass, double[] height, double target, double ppm)
            {
                if (mass == null || height == null)
                    throw new InvalidDataException("Missing RAW centroid array.");
                int n = mass.Length;
                if (n == 0 || n != height.Length)
                    throw new InvalidDataException("Incomplete RAW centroid stream.");
                int end = checked(Size + 12 * n);
                if (end > Data.Length)
                    Array.Resize(ref Data, Math.Max(end, checked(Data.Length * 2)));
                Buffer.BlockCopy(mass, 0, Data, Size, 8 * n);
                fixed (byte* start = Data)
                {
                    float* dst = (float*)(start + Size + 8 * n);
                    double previous = Double.NegativeInfinity;
                    for (int i = 0; i < n; ++i)
                    {
                        double m = mass[i];
                        if (!(m >= previous) || Double.IsInfinity(m))
                            throw new InvalidDataException("Invalid centroid mass.");
                        previous = m;
                        dst[i] = (float)height[i];
                    }

                    // Match native_match_v1 against the float values just stored.
                    // Lower bound selects the first exact duplicate. Between two
                    // masses the left candidate is the last duplicate on its side.
                    int low = 0, high = n;
                    while (low < high)
                    {
                        int middle = low + ((high - low) >> 1);
                        if (mass[middle] < target) low = middle + 1;
                        else high = middle;
                    }
                    int left = low == 0 ? 0 : low - 1;
                    int right = low == n ? n - 1 : low;
                    double dl = Math.Abs(mass[left] - target);
                    double dr = Math.Abs(mass[right] - target);
                    int peak = dl <= dr ? left : right;
                    double distance = dl <= dr ? dl : dr;
                    // Preserve the division rounding and inclusive ppm threshold.
                    Size = end;
                    return (distance / target) * 1e6 <= ppm ? dst[peak] : 0.0f;
                }
            }
        }

        public readonly int[] Scans, Frames, Lengths;
        public readonly double[] RT;
        public readonly float[] Signal;
        public int Count { get; private set; }

        private ReferenceCentroids(int size)
        {
            Scans = new int[size];
            Frames = new int[size];
            Lengths = new int[size];
            RT = new double[size];
            Signal = new float[size];
        }

        // Isolate the newer vendor API so older readers can still JIT the classic path.
        [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.NoInlining)]
        private static void ReadSimplified(IRawDataPlus raw, int scan, out double[] mass, out double[] height)
        {
            var native = raw.GetSimplifiedCentroids(scan);
            if (native == null) throw new InvalidDataException("Missing simplified RAW centroid stream.");
            mass = native.Masses;
            height = native.Intensities;
        }

        private void Decode(IRawDataPlus raw, int first, int index, Block block, double target, double ppm,
                            bool lite)
        {
            block.Size = 0;
            int offset = index * BlockSize;
            int end = Math.Min(offset + BlockSize, Lengths.Length);
            for (int i = offset; i < end; ++i)
            {
                int scan = first + i;
                var filter = raw.GetFilterForScanNumber(scan);
                if (filter == null || String.IsNullOrEmpty(filter.ToString()))
                    throw new InvalidDataException("Missing RAW scan filter.");
                if ((int)filter.MSOrder != 1) continue;
                double[] mass, height;
                if (lite)
                    ReadSimplified(raw, scan, out mass, out height);
                else
                {
                    var native = raw.GetCentroidStream(scan, false);
                    if (native == null || native.Length == 0)
                        throw new InvalidDataException("Missing RAW centroid stream.");
                    mass = native.Masses;
                    height = native.Intensities;
                }
                Signal[i] = block.Append(mass, height, target, ppm);
                Lengths[i] = mass.Length;
                RT[i] = raw.RetentionTimeFromScanNumber(scan) * 60.0;
            }
        }

        // The caller owns manager. Only per-worker accessors are disposed here.
        public static ReferenceCentroids Read(IRawFileThreadManager manager, string destination,
                                              int first, int last, int workers, double target, double ppm)
        {
            return ReadCore(manager, destination, first, last, workers, target, ppm, false);
        }

        // The caller discards a partial cache before retrying Read on unsupported input.
        public static ReferenceCentroids ReadLite(IRawFileThreadManager manager, string destination,
                                                  int first, int last, int workers, double target, double ppm)
        {
            return ReadCore(manager, destination, first, last, workers, target, ppm, true);
        }

        private static ReferenceCentroids ReadCore(IRawFileThreadManager manager, string destination,
                                                    int first, int last, int workers, double target, double ppm,
                                                    bool lite)
        {
            if (manager == null) throw new ArgumentNullException("manager");
            if (last < first) throw new ArgumentOutOfRangeException("last");
            if (workers < 1) throw new ArgumentOutOfRangeException("workers");
            if (!(target > 0) || Double.IsInfinity(target)) throw new ArgumentOutOfRangeException("target");
            if (!(ppm >= 0) || Double.IsInfinity(ppm)) throw new ArgumentOutOfRangeException("ppm");
            int size = checked(last - first + 1);
            int blocks = checked(size + BlockSize - 1) / BlockSize;
            int lanes = Math.Min(blocks, Math.Min(workers, 16));
            var rows = new ReferenceCentroids(size);
            var pending = new Block[blocks];
            var free = new Stack<Block>();
            for (int i = 0; i < Math.Min(blocks, 2 * lanes); ++i) free.Push(new Block());
            int next = 0, written = 0;
            bool failed = false;
            using (var file = new FileStream(destination, FileMode.CreateNew, FileAccess.Write,
                                             FileShare.None, 65536, FileOptions.SequentialScan))
            {
                Parallel.For(0, lanes, worker =>
                {
                    try
                    {
                        using (var raw = manager.CreateThreadAccessor())
                        {
                            if (!raw.IsOpen || raw.IsError || raw.InAcquisition)
                                throw new IOException("Unavailable RAW thread accessor.");
                            raw.SelectInstrument(Device.MS, 1);
                            if (lite && raw.IncludeReferenceAndExceptionData)
                                throw new NotSupportedException("Use the full reader for reference and exception data.");
                            while (true)
                            {
                                int index;
                                Block block;
                                lock (free)
                                {
                                    while (!failed && next < blocks && free.Count == 0)
                                        Monitor.Wait(free);
                                    if (failed || next >= blocks) return;
                                    index = next++;
                                    block = free.Pop();
                                }
                                rows.Decode(raw, first, index, block, target, ppm, lite);
                                // Any worker may commit a contiguous run. No worker
                                // needs to wait for its own block to be written.
                                lock (free)
                                {
                                    pending[index] = block;
                                    while (written < blocks && pending[written] != null)
                                    {
                                        var ready = pending[written];
                                        file.Write(ready.Data, 0, ready.Size);
                                        pending[written++] = null;
                                        free.Push(ready);
                                    }
                                    Monitor.PulseAll(free);
                                }
                            }
                        }
                    }
                    catch
                    {
                        lock (free) { failed = true; Monitor.PulseAll(free); }
                        throw;
                    }
                });
                if (written != blocks) throw new InvalidDataException("Incomplete RAW read.");
            }
            // Compact only after the workers finish. MS2 skips leave zero lengths,
            // and frame ids still include those scans in their original positions.
            for (int i = 0; i < size; ++i)
            {
                if (rows.Lengths[i] == 0) continue;
                int dst = rows.Count++;
                rows.Scans[dst] = first + i;
                rows.Frames[dst] = i;
                rows.Lengths[dst] = rows.Lengths[i];
                rows.RT[dst] = rows.RT[i];
                rows.Signal[dst] = rows.Signal[i];
            }
            return rows;
        }
    }
}
