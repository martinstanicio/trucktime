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

IF OBJECT_ID(N'dbo.patentes_conocidas', N'U') IS NULL
BEGIN
    CREATE TABLE dbo.patentes_conocidas (
        patente VARCHAR(7) PRIMARY KEY,
        total_visitas INT NOT NULL DEFAULT 1,
        ultima_vez_vista DATETIME2(0) NOT NULL
    );
END;
GO
