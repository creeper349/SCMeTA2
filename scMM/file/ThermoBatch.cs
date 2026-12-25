using System;
using System.IO;
using ThermoFisher.CommonCore.Data.Business;
using ThermoFisher.CommonCore.Data.FilterEnums;
using ThermoFisher.CommonCore.Data.Interfaces;
using ThermoFisher.CommonCore.RawFileReader;

namespace Scmeta.Raw
{
    public sealed class Batch
    {
        public int[] Numbers, Levels, Polarity, CentroidOffsets, ProfileOffsets;
        public byte[] IsCentroid;
        public double[] Rt, CentroidMz, ProfileMz;
        public float[] Tic, CentroidI, ProfileI;

        internal Batch(int size)
        {
            Numbers = new int[size];
            Levels = new int[size];
            Polarity = new int[size];
            IsCentroid = new byte[size];
            Rt = new double[size];
            Tic = new float[size];
        }

        internal void Trim(int size)
        {
            if (size == Numbers.Length) return;
            Array.Resize(ref Numbers, size);
            Array.Resize(ref Levels, size);
            Array.Resize(ref Polarity, size);
            Array.Resize(ref IsCentroid, size);
            Array.Resize(ref Rt, size);
            Array.Resize(ref Tic, size);
        }
    }

    // Keep references to vendor arrays until each contiguous output can be allocated once.
    internal sealed class Peaks
    {
        private readonly double[][] masses, intensities;

        internal Peaks(int size)
        {
            masses = new double[size][];
            intensities = new double[size][];
        }

        internal void Add(int row, double[] x, double[] y)
        {
            masses[row] = x;
            intensities[row] = y;
        }

        internal void Pack(int count, out int[] offsets, out double[] mz, out float[] signal)
        {
            offsets = new int[count + 1];
            for (int i = 0; i < count; ++i)
                offsets[i + 1] = checked(offsets[i] + (masses[i] == null ? 0 : masses[i].Length));
            mz = new double[offsets[count]];
            signal = new float[offsets[count]];
            for (int i = 0; i < count; ++i)
            {
                int start = offsets[i], length = offsets[i + 1] - start;
                if (length == 0) continue;
                Array.Copy(masses[i], 0, mz, start, length);
                double[] y = intensities[i];
                for (int j = 0; j < length; ++j) signal[start + j] = (float)y[j];
            }
        }
    }

    public sealed class Reader : IDisposable
    {
        private readonly IRawDataExtended file;
        public readonly int First, Last;
        public readonly string Model, Name;
        public readonly DateTime CreationDate;

        public Reader(string path)
        {
            file = RawFileReaderAdapter.FileFactory(path);
            try
            {
                if (!file.IsOpen || file.IsError)
                    throw new IOException("Thermo RawFileReader could not open: " + path);
                if (file.InAcquisition)
                    throw new IOException("Thermo RAW file is still being acquired: " + path);
                file.SelectInstrument(Device.MS, 1);
                First = file.RunHeaderEx.FirstSpectrum;
                Last = file.RunHeaderEx.LastSpectrum;
                var instrument = file.GetInstrumentData();
                Model = instrument.Model ?? "";
                Name = instrument.Name ?? "";
                CreationDate = file.FileHeader.CreationDate;
            }
            catch
            {
                file.Dispose();
                throw;
            }
        }

        public Batch Read(int first, int last, bool centroid, bool profile, bool tic)
        {
            int[] numbers = new int[Math.Max(0, last - first + 1)];
            for (int i = 0; i < numbers.Length; ++i) numbers[i] = first + i;
            return ReadSelected(numbers, centroid, profile, tic);
        }

        public Batch ReadSelected(int[] numbers, bool centroid, bool profile, bool tic)
        {
            var result = new Batch(numbers.Length);
            var centroids = new Peaks(numbers.Length);
            var profiles = new Peaks(numbers.Length);
            int row = 0;
            foreach (int scan in numbers)
            {
                try
                {
                    var filter = file.GetFilterForScanNumber(scan);
                    if (filter == null || String.IsNullOrEmpty(filter.ToString())) continue;
                    var stats = file.GetScanStatsForScanNumber(scan);
                    result.Numbers[row] = scan;
                    result.Levels[row] = (int)filter.MSOrder;
                    result.Polarity[row] = filter.Polarity == PolarityType.Positive ? 1 :
                                           filter.Polarity == PolarityType.Negative ? -1 : 0;
                    result.IsCentroid[row] = (byte)(stats.IsCentroidScan ? 1 : 0);
                    result.Rt[row] = stats.StartTime * 60.0;

                    bool ft = stats.IsCentroidScan && stats.SpectrumPacketType == SpectrumPacketType.FtCentroid;
                    var peaks = centroid || (ft && (profile || tic)) ? file.GetCentroidStream(scan, false) : null;
                    bool hasTable = peaks != null && peaks.Length > 0;
                    if (centroid && hasTable) centroids.Add(row, peaks.Masses, peaks.Intensities);
                    if (profile || tic)
                    {
                        double[] x, y;
                        if (ft && hasTable)
                        {
                            x = peaks.Masses;
                            y = peaks.Intensities;
                        }
                        else
                        {
                            var segment = file.GetSegmentedScanFromScanNumber(scan, stats);
                            x = segment.Positions;
                            y = segment.Intensities;
                        }
                        if (profile) profiles.Add(row, x, y);
                        if (tic)
                        {
                            // Match MSSpectrum.calculateTIC() by summing float32 values in scan order.
                            float sum = 0;
                            for (int j = 0; j < y.Length; ++j) sum += (float)y[j];
                            result.Tic[row] = sum;
                        }
                    }
                    ++row;
                }
                catch (Exception ex)
                {
                    throw new IOException("RAW scan " + scan + ": " + ex.Message, ex);
                }
            }
            result.Trim(row);
            centroids.Pack(row, out result.CentroidOffsets, out result.CentroidMz, out result.CentroidI);
            profiles.Pack(row, out result.ProfileOffsets, out result.ProfileMz, out result.ProfileI);
            return result;
        }

        public void Dispose()
        {
            file.Dispose();
        }
    }
}
