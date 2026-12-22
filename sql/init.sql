-- TruckTime SQL Server 2023 Schema

IF DB_ID(N'trucktime') IS NULL
BEGIN
    CREATE DATABASE [trucktime];
END;
GO

USE [trucktime];
GO

IF OBJECT_ID(N'dbo.despachos_camiones', N'U') IS NULL
BEGIN
    CREATE TABLE dbo.despachos_camiones (
        ID BIGINT IDENTITY(1,1) PRIMARY KEY,
        patente VARCHAR(7) NOT NULL,
        hora_llegada DATETIME2(0) NOT NULL,
        hora_salida DATETIME2(0) NULL,
        confirmacion BIT NOT NULL DEFAULT 0
    );
END;
GO

IF NOT EXISTS (
    SELECT 1
    FROM sys.indexes
    WHERE name = N'IX_despachos_confirmacion_salida'
      AND object_id = OBJECT_ID(N'dbo.despachos_camiones')
)
BEGIN
    CREATE INDEX IX_despachos_confirmacion_salida
        ON dbo.despachos_camiones (confirmacion, hora_salida, patente);
END;
GO

IF NOT EXISTS (
    SELECT 1
    FROM sys.indexes
    WHERE name = N'IX_despachos_patente_llegada'
      AND object_id = OBJECT_ID(N'dbo.despachos_camiones')
)
BEGIN
    CREATE INDEX IX_despachos_patente_llegada
        ON dbo.despachos_camiones (patente, hora_llegada DESC);
END;
GO

IF OBJECT_ID(N'dbo.patentes', N'U') IS NULL
BEGIN
    CREATE TABLE dbo.patentes (
        patente VARCHAR(7) NOT NULL PRIMARY KEY
    );
END;
GO

IF OBJECT_ID(N'dbo.TruckTime', N'U') IS NULL
BEGIN
    CREATE TABLE dbo.TruckTime (
        id TINYINT NOT NULL PRIMARY KEY CHECK (id = 1),
        yellow_threshold_minutes INT NOT NULL CHECK (yellow_threshold_minutes > 0),
        red_threshold_minutes INT NOT NULL CHECK (red_threshold_minutes > yellow_threshold_minutes)
    );
END;
GO

IF NOT EXISTS (SELECT 1 FROM dbo.TruckTime WHERE id = 1)
BEGIN
    INSERT INTO dbo.TruckTime (id, yellow_threshold_minutes, red_threshold_minutes)
    VALUES (1, 30, 60);
END;
GO
