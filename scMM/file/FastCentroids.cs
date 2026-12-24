// Read a bounded number of centroid blocks with one Thermo cursor per worker.
// The NativeFrames replay format is unchanged (f64 m/z followed by f32 height).
using System;
using System.Collections.Generic;
using System.IO;
using System.Threading;
using System.Threading.Tasks;
using ThermoFisher.CommonCore.Data.Business;
using ThermoFisher.CommonCore.Data.Interfaces;

namespace SCMeTALocal.V5
{
    public sealed class FastCentroids
    {
        private const int BlockSize = 96;
        private sealed class Block
        {
            public byte[] Data = new byte[1024 * 1024];
            public int Size;

            public unsafe void Append(double[] mass, double[] height)
            {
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
                }
                Size = end;
            }
        }

        public readonly int[] Scans, Frames, Lengths;
        public readonly double[] RT;
        public int Count { get; private set; }

        private FastCentroids(int size)
        {
            Scans = new int[size];
            Frames = new int[size];
            Lengths = new int[size];
            RT = new double[size];
        }

        private void Decode(IRawDataPlus raw, int first, int index, Block block)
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
                var native = raw.GetCentroidStream(scan, false);
                if (native == null || native.Length == 0)
                    throw new InvalidDataException("Missing RAW centroid stream.");
                double[] mass = native.Masses;
                block.Append(mass, native.Intensities);
                Lengths[i] = mass.Length;
                RT[i] = raw.RetentionTimeFromScanNumber(scan) * 60.0;
            }
        }

        public static FastCentroids Read(IRawFileThreadManager manager, string destination,
                                         int first, int last, int workers)
        {
            int size = checked(last - first + 1);
            int blocks = checked(size + BlockSize - 1) / BlockSize;
            int lanes = Math.Min(blocks, workers);
            var rows = new FastCentroids(size);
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
                                rows.Decode(raw, first, index, block);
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
            }
            return rows;
        }
    }
}
