// Two bounded blocks per Thermo cursor. A single consumer performs all
// resampling in scan order using the caller's strict binary64 C kernel.
using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using System.Threading;
using ThermoFisher.CommonCore.Data.Business;
using ThermoFisher.CommonCore.Data.Interfaces;

namespace SCMeTALocal.V6
{
    public sealed class ProfilePipeline
    {
        [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
        private unsafe delegate int Resample(double* grid, UIntPtr length, double* mass,
                                             double* height, UIntPtr n, double* result);

        private sealed class Block
        {
            public readonly double[][] Mass, Height;
            public int Count;
            public bool Ready;
            public Block(int capacity)
            {
                Mass = new double[capacity][];
                Height = new double[capacity][];
            }

            public void Append(double[] x, double[] y)
            {
                if (x == null || y == null || x.Length < 2 || x.Length != y.Length)
                    throw new InvalidOperationException("Incomplete profile scan.");
                int i = Count++;
                Mass[i] = x;
                // Retain a reusable scratch array, never modify the vendor array.
                // Only x.Length entries are passed to the strict resampler.
                double[] rounded = Height[i];
                if (rounded == null || rounded.Length < y.Length)
                    Height[i] = rounded = new double[checked(y.Length + y.Length / 8)];
                for (int k = 0; k < y.Length; ++k)
                    rounded[k] = (double)(float)y[k];
            }
        }

        private readonly IRawFileThreadManager manager;
        private readonly int[] scans, offsets;
        private readonly bool[] keep;
        private readonly double[] tic;
        private readonly Block[] ring;
        private readonly int lanes;
        private int claimed, retired;
        private bool stopping;
        private Exception failure;

        private ProfilePipeline(IRawFileThreadManager source, int[] all, int[] selected,
                                bool includeTic, int workers)
        {
            manager = source;
            scans = includeTic ? all : selected;
            tic = new double[includeTic ? scans.Length : 0];
            keep = new bool[scans.Length];
            int j = 0;
            for (int i = 0; i < scans.Length; ++i)
            {
                if (i > 0 && scans[i] <= scans[i-1])
                    throw new ArgumentException("Expected strictly increasing scans.");
                if (j < selected.Length && scans[i] == selected[j])
                {
                    keep[i] = true;
                    ++j;
                }
            }
            if (j != selected.Length)
                throw new ArgumentException("Selected scans must be an ordered MS1 subset.");

            // The second limit bounds retained profile arrays even when the selected
            // windows are dense. TIC-only scans retain no mz or intensity arrays.
            int capacity = Math.Min(8, 32 / workers);
            var starts = new List<int>();
            for (int i = 0; i < scans.Length; )
            {
                starts.Add(i);
                int end = Math.Min(scans.Length, i + 32);
                int profiles = 0;
                while (i < end && profiles < capacity)
                    if (keep[i++]) ++profiles;
            }
            lanes = Math.Min(workers, starts.Count);
            ring = new Block[Math.Min(2 * lanes, starts.Count)];
            for (int i = 0; i < ring.Length; ++i) ring[i] = new Block(capacity);
            starts.Add(scans.Length);
            offsets = starts.ToArray();
        }

        private void Decode(IRawDataPlus raw, int index, Block block)
        {
            block.Count = 0;
            for (int i = offsets[index]; i < offsets[index+1]; ++i)
            {
                int scan = scans[i];
                var stats = raw.GetScanStatsForScanNumber(scan);
                double[] x = null, y;
                if (stats.IsCentroidScan && stats.SpectrumPacketType.ToString() == "FtCentroid")
                {
                    var stream = raw.GetCentroidStream(scan, false);
                    if (keep[i]) x = stream.Masses;
                    y = stream.Intensities;
                }
                else
                {
                    var stream = raw.GetSegmentedScanFromScanNumber(scan, stats);
                    if (keep[i]) x = stream.Positions;
                    y = stream.Intensities;
                }
                if (tic.Length != 0)
                {
                    float total = 0.0f;
                    for (int k = 0; k < y.Length; ++k)
                        total = (float)(total + (float)y[k]);
                    tic[i] = total;
                }
                if (keep[i]) block.Append(x, y);
            }
        }

        private void Produce()
        {
            try
            {
                using (var raw = manager.CreateThreadAccessor())
                {
                    if (!raw.IsOpen || raw.IsError || raw.InAcquisition)
                        throw new InvalidOperationException("Unavailable or acquiring RAW.");
                    raw.SelectInstrument(Device.MS, 1);
                    while (true)
                    {
                        int index;
                        lock (ring)
                        {
                            while (!stopping && claimed < offsets.Length - 1 &&
                                   claimed - retired == ring.Length)
                                Monitor.Wait(ring);
                            if (stopping || claimed == offsets.Length - 1) return;
                            index = claimed++;
                        }
                        Block block = ring[index % ring.Length];
                        Decode(raw, index, block);
                        lock (ring)
                        {
                            block.Ready = true;
                            if (index == retired) Monitor.PulseAll(ring);
                        }
                    }
                }
            }
            catch (Exception ex)
            {
                lock (ring)
                {
                    if (failure == null) failure = ex;
                    stopping = true;
                    Monitor.PulseAll(ring);
                }
            }
        }

        private unsafe int Consume(Resample add, double* grid, UIntPtr length, double* sum)
        {
            int accepted = 0;
            for (int index = 0; index < offsets.Length - 1; ++index)
            {
                Block block = ring[index % ring.Length];
                lock (ring)
                {
                    while (!stopping && !block.Ready) Monitor.Wait(ring);
                    if (stopping) break;
                }
                for (int i = 0; i < block.Count; ++i)
                {
                    double[] mass = block.Mass[i];
                    fixed (double* x = mass, y = block.Height[i])
                    {
                        int status = add(grid, length, x, y, new UIntPtr((uint)mass.Length), sum);
                        if (status < 0) throw new InvalidOperationException("Unsupported profile scan.");
                        accepted += status;
                    }
                    block.Mass[i] = null;
                }
                // Return ownership only after the last call using this block.
                lock (ring)
                {
                    block.Ready = false;
                    ++retired;
                    Monitor.PulseAll(ring);
                }
            }
            return accepted;
        }

        // The caller owns the manager, DLL, grid and output. Discard the partial
        // output on failure. No producer accesses a native resampling pointer.
        public static unsafe double[] Sum(IRawFileThreadManager manager, int[] allScans,
                                          int[] selected, bool includeTic, int workers,
                                          long gridPtr, long gridLength, long sumPtr, long kernelPtr)
        {
            if (manager == null || selected == null || (includeTic && allScans == null)
                || workers < 0 || IntPtr.Size != 8 || gridPtr == 0 || sumPtr == 0
                || kernelPtr == 0 || gridLength < 2 || gridPtr == sumPtr
                || ((gridPtr | sumPtr) & 7) != 0)
                throw new ArgumentException("Invalid profile pipeline arguments.");
            int count = Math.Min(16, workers == 0 ? Environment.ProcessorCount : workers);
            var pipeline = new ProfilePipeline(manager, allScans, selected, includeTic, count);
            var add = (Resample)Marshal.GetDelegateForFunctionPointer(
                new IntPtr(kernelPtr), typeof(Resample));
            var threads = new Thread[pipeline.lanes];
            int started = 0, accepted;
            try
            {
                for (; started < threads.Length; ++started)
                {
                    var thread = new Thread(pipeline.Produce);
                    thread.IsBackground = true;
                    threads[started] = thread;
                    thread.Start();
                }
                accepted = pipeline.Consume(add, (double*)gridPtr,
                                            new UIntPtr((ulong)gridLength), (double*)sumPtr);
            }
            finally
            {
                lock (pipeline.ring)
                {
                    pipeline.stopping = true;
                    Monitor.PulseAll(pipeline.ring);
                }
                for (int i = 0; i < started; ++i) threads[i].Join();
            }
            if (pipeline.failure != null)
                throw new InvalidOperationException("Profile read failed.", pipeline.failure);
            if (selected.Length != 0 && accepted == 0)
                throw new InvalidOperationException("No selected profiles intersect the grid.");
            return pipeline.tic;
        }
    }
}
